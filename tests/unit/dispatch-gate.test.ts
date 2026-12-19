import { describe, expect, it } from "vitest";
import {
  DispatchGate,
  DispatchRefusedError,
  ProviderStopError,
  stopStatusesFor,
} from "../../src/lib/cost/dispatch-gate";
import { unverifiedLimits } from "../../src/lib/cost/quota";
import { callWithBudget, SpendGuard, wasNotDispatched } from "../../src/lib/cost/spend-guard";
import { NotDispatchedAbortError, ProviderError } from "../../src/lib/llm/errors";
import { createFakeChat } from "../helpers/fake-chat";

const request = { system: "s", userMessage: "u" };

describe("DispatchGate", () => {
  it("refuses the generation call past its ceiling, and token counts once none may follow", async () => {
    const { chat, stats } = createFakeChat(() => ({ text: "ok" }));
    const gate = new DispatchGate({ maxGenerationCalls: 2 });
    const gated = gate.wrap(chat);
    await gated.countInputTokens(request);
    await gated.generate(request);
    await gated.generate(request);
    const refused = await gated.generate(request).catch((e) => e);
    expect(refused).toBeInstanceOf(DispatchRefusedError);
    expect(wasNotDispatched(refused)).toBe(true); // so the guard settles it at $0
    await expect(gated.countInputTokens(request)).rejects.toThrow(/ceiling of 2 generation/);
    expect(() => gated.preflight!("count")).toThrow(DispatchRefusedError);
    expect(() => gated.preflight!("generate")).toThrow(DispatchRefusedError);
    expect(stats).toMatchObject({ generates: 2, counts: 1 });
    expect([gate.generationCalls, gate.tokenCountCalls]).toEqual([2, 1]);
  });

  it("lets a counted request generate, and retry, at the token-count ceiling", async () => {
    const { chat, stats } = createFakeChat(() => ({ text: "ok" }));
    const gate = new DispatchGate({ maxGenerationCalls: 2, maxTokenCountCalls: 1 });
    const gated = gate.wrap(chat);
    await gated.countInputTokens(request);
    expect(() => gated.preflight!("generate")).not.toThrow();
    expect(() => gated.preflight!("count")).toThrow(/ceiling of 1 token-count/);
    await gated.generate(request);
    await gated.generate(request); // a provider retry reuses the count
    await expect(gated.generate(request)).rejects.toThrow(/ceiling of 2 generation/);
    await expect(gated.countInputTokens(request)).rejects.toThrow(DispatchRefusedError);
    expect(stats).toMatchObject({ counts: 1, generates: 2 });
  });

  it("refuses a token count once no generation call may follow it", async () => {
    const { chat, stats } = createFakeChat(() => ({ text: "ok" }));
    const gate = new DispatchGate({ maxGenerationCalls: 1, maxTokenCountCalls: 5 });
    const gated = gate.wrap(chat);
    await gated.countInputTokens(request);
    await gated.generate(request);
    await expect(gated.countInputTokens(request)).rejects.toThrow(/ceiling of 1 generation/);
    expect(stats).toMatchObject({ counts: 1, generates: 1 });
  });

  it("closes both operations after a stopping status", async () => {
    const { chat } = createFakeChat(() => {
      throw new ProviderError("Gemini returned 402", 402, false);
    });
    const gate = new DispatchGate({ stopOnStatus: stopStatusesFor("paid") });
    const gated = gate.wrap(chat);
    await expect(gated.generate(request)).rejects.toBeInstanceOf(ProviderStopError);
    expect(() => gated.preflight!("count")).toThrow(/returned 402/);
    expect(() => gated.preflight!("generate")).toThrow(/returned 402/);
  });

  it("caps token counts separately when asked", async () => {
    const { chat } = createFakeChat(() => ({ text: "ok" }));
    const gated = new DispatchGate({ maxTokenCountCalls: 1 }).wrap(chat);
    await gated.countInputTokens(request);
    await expect(gated.countInputTokens(request)).rejects.toThrow(/ceiling of 1 token-count/);
  });

  it("doesn't count an attempt that was never sent", async () => {
    const controller = new AbortController();
    controller.abort();
    const { chat } = createFakeChat(() => {
      throw new NotDispatchedAbortError(controller.signal);
    });
    const gate = new DispatchGate({ maxGenerationCalls: 1 });
    await expect(gate.wrap(chat).generate(request)).rejects.toThrow();
    expect(gate.generationCalls).toBe(0);
    expect(gate.refusalFor("generate")).toBeNull();
  });

  it("turns a stopping status into a non-retryable stop that closes the gate", async () => {
    const { chat, stats } = createFakeChat(() => {
      throw new ProviderError("Gemini returned 429", 429, true);
    });
    const gate = new DispatchGate({ stopOnStatus: stopStatusesFor("paid") });
    const gated = gate.wrap(chat);
    const guard = new SpendGuard(1);
    const error = await callWithBudget(
      guard,
      { label: "answer", worstCaseUsd: 0.07, backoffMs: () => 0 },
      async () => ({ value: await gated.generate(request), actualUsd: 0.01 }),
    ).catch((e) => e);
    expect(error).toBeInstanceOf(ProviderStopError);
    expect(error).toMatchObject({ status: 429, retryable: false });
    expect(stats.generates).toBe(1); // the guard didn't retry it
    expect(guard.spentUsd).toBeCloseTo(0.07, 9); // sent, so counted at its full reservation
    expect(gate.stoppedBy).toMatch(/returned 429/);
    await expect(gated.countInputTokens(request)).rejects.toThrow(DispatchRefusedError);
  });

  it("leaves other statuses, and every status on the free tier, to the usual retries", async () => {
    expect(stopStatusesFor("free")).toEqual([]);
    expect(stopStatusesFor("paid")).toEqual([402, 429]);
    const { chat } = createFakeChat(() => {
      throw new ProviderError("Gemini returned 503", 503, true);
    });
    const gate = new DispatchGate({ stopOnStatus: stopStatusesFor("paid") });
    const error = await gate
      .wrap(chat)
      .generate(request)
      .catch((e) => e);
    expect(error).not.toBeInstanceOf(ProviderStopError);
    expect(error).toMatchObject({ status: 503, retryable: true });
    expect(gate.refusalFor("count")).toBeNull();
  });
});

describe("callWithBudget's beforeAttempt", () => {
  it("runs before every attempt, ahead of its reservation, and ends the call when it throws", async () => {
    const guard = new SpendGuard(1);
    let attempts = 0;
    let allowed = 2;
    const error = await callWithBudget(
      guard,
      {
        label: "answer",
        worstCaseUsd: 0.07,
        backoffMs: () => 0,
        beforeAttempt: () => {
          if (allowed-- <= 0) throw new DispatchRefusedError("test ceiling");
        },
      },
      async () => {
        attempts++;
        throw new ProviderError("Gemini returned 503", 503, true);
      },
    ).catch((e) => e);
    expect(error).toBeInstanceOf(DispatchRefusedError);
    expect(attempts).toBe(2); // the third attempt was never reserved or sent
    expect(guard.reservedUsd).toBe(0);
    expect(guard.spentUsd).toBeCloseTo(0.14, 9);
  });
});

describe("unverifiedLimits", () => {
  it("explains a missing paid limit and is quiet for the recorded free ones", () => {
    expect(unverifiedLimits("gemini-3.8-flash", "free")).toBeNull();
    expect(unverifiedLimits("gemini-3.8-flash", "paid")).toMatch(
      /gemini-3.8-flash has no verified paid-tier limits \(GEMINI_TIER=paid\)/,
    );
  });
});
