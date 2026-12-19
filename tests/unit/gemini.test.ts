import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { accountingProblem, answerReservationUsd } from "../../src/lib/answer/answer";
import { chatCostUsd, pricingFor } from "../../src/lib/cost/pricing";
import {
  ProviderError,
  ProviderResponseError,
  ProviderTimeoutError,
} from "../../src/lib/llm/errors";
import { createGeminiChatModel, type GeminiResponse } from "../../src/lib/llm/gemini";
import { stalledBody } from "../helpers/stalled-fetch";

// These tests check the adapter's accounting at the Argon rates recorded for November 2026
// ($2/$10 per M), so they run on a day those rates covered. After their validUntil, pricingFor
// fails closed instead of using a stale rate; the expiry tests below cover that.
const RECORDED_RATE_DAY = new Date("2026-11-15T12:00:00Z");

beforeAll(() => {
  vi.useFakeTimers({ toFake: ["Date"], shouldAdvanceTime: true });
  vi.setSystemTime(RECORDED_RATE_DAY);
});
afterAll(() => {
  vi.useRealTimers();
});

describe("a price past its validUntil date", () => {
  it("fails closed instead of using a stale rate", () => {
    expect(pricingFor("gemini-4-argon", new Date("2026-11-30T23:00:00Z")).inputPerMTok).toBe(2);
    expect(() => pricingFor("gemini-4-argon", new Date("2026-12-01T00:00:00Z"))).toThrow(
      'The price for "gemini-4-argon" expired after 2026-11-30',
    );
  });
});

const ARGON = "gemini-4-argon";
const argon = { model: ARGON, fallbackModel: null };
const request = { system: "rules", userMessage: "question" };

/** A normal Argon answer; `over` replaces top-level fields. */
const answer = (over: Partial<GeminiResponse> = {}): GeminiResponse => ({
  candidates: [
    {
      content: {
        parts: [
          { text: "Thinking it through.", thought: true },
          { text: "B-trees handle range queries [S1]." },
        ],
      },
      finishReason: "STOP",
    },
  ],
  usageMetadata: {
    promptTokenCount: 1000,
    candidatesTokenCount: 100,
    thoughtsTokenCount: 400,
    totalTokenCount: 1500,
  },
  modelVersion: ARGON,
  ...over,
});

function model(fetchFn: typeof fetch, timeoutMs = 5000) {
  return createGeminiChatModel({
    apiKey: "test-key",
    model: ARGON,
    maxTokens: 8192,
    thinkingLevel: "low",
    timeoutMs,
    fetchFn,
  });
}
const replying = (body: unknown, status = 200) =>
  vi.fn<typeof fetch>(async () => Response.json(body, { status }));
const generate = (body: unknown) => model(replying(body)).generate(request);

describe("the Gemini adapter's requests", () => {
  it("sends the documented settings, with the key in a header and no sampling parameters", async () => {
    const fetchFn = replying(answer());
    await model(fetchFn).generate(request);
    const [url, init] = fetchFn.mock.calls[0]!;
    expect(url).toBe(
      "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-argon:generateContent",
    );
    expect(String(url)).not.toContain("test-key");
    expect((init?.headers as Record<string, string>)["x-goog-api-key"]).toBe("test-key");
    const body = JSON.parse(String(init?.body));
    expect(body).toEqual({
      systemInstruction: { parts: [{ text: "rules" }] },
      contents: [{ role: "user", parts: [{ text: "question" }] }],
      generationConfig: { maxOutputTokens: 8192, thinkingConfig: { thinkingLevel: "low" } },
    });
  });

  it("counts tokens for the same system instruction and message", async () => {
    const fetchFn = replying({ totalTokens: 1234 });
    expect(await model(fetchFn).countInputTokens(request)).toBe(1234);
    const [url, init] = fetchFn.mock.calls[0]!;
    expect(url).toMatch(/models\/gemini-4-argon:countTokens$/);
    expect(JSON.parse(String(init?.body))).toEqual({
      generateContentRequest: {
        model: "models/gemini-4-argon",
        systemInstruction: { parts: [{ text: "rules" }] },
        contents: [{ role: "user", parts: [{ text: "question" }] }],
      },
    });
  });

  it("reserves twice the output cap, since thinking is reported to overshoot it", () => {
    const chat = model(replying(answer()));
    expect(chat.reservedOutputTokens).toBe(16_384);
    // (1000 × 1.02 + 50) input at $2/M + 16,384 output at $10/M.
    expect(answerReservationUsd(1000, chat, pricingFor)).toBeCloseTo(
      (1070 * 2 + 16_384 * 10) / 1e6,
      9,
    );
  });
});

describe("the Gemini adapter's results", () => {
  it("returns only the answer text, not thought parts, with usage priced per token type", async () => {
    const result = await generate(answer());
    expect(result).toMatchObject({
      text: "B-trees handle range queries [S1].",
      stopReason: "end_turn",
      refusalCategory: null,
      servedBy: ARGON,
    });
    expect(result.usage).toEqual([
      {
        kind: "message",
        model: ARGON,
        inputTokens: 1000,
        outputTokens: 500, // response + thoughts
        cacheCreationInputTokens: 0,
        cacheReadInputTokens: 0,
      },
    ]);
    expect(accountingProblem(result, argon, pricingFor)).toBeNull();
    expect(chatCostUsd(result.usage)).toBeCloseTo((1000 * 2 + 500 * 10) / 1e6, 9);
  });

  it("prices implicitly cached prompt tokens at the cache rate", async () => {
    const usage = { ...answer().usageMetadata, cachedContentTokenCount: 600 };
    const result = await generate(answer({ usageMetadata: usage }));
    expect(result.usage[0]).toMatchObject({ inputTokens: 400, cacheReadInputTokens: 600 });
    expect(chatCostUsd(result.usage)).toBeCloseTo((400 * 2 + 600 * 0.1 + 500 * 10) / 1e6, 9);
  });

  it("derives output from the total, so a missing thoughts count still gets billed", async () => {
    const usage = { promptTokenCount: 1000, candidatesTokenCount: 100, totalTokenCount: 1500 };
    const result = await generate(answer({ usageMetadata: usage }));
    expect(result.usage[0]!.outputTokens).toBe(500);
  });

  it("uses the per-part counts when they add up to more than the total says", async () => {
    const usage = {
      promptTokenCount: 1000,
      candidatesTokenCount: 300,
      thoughtsTokenCount: 400,
      totalTokenCount: 1500,
    };
    const result = await generate(answer({ usageMetadata: usage }));
    expect(result.usage[0]!.outputTokens).toBe(700);
  });

  it.each([
    ["no usage at all", undefined],
    ["no prompt count", { candidatesTokenCount: 100, totalTokenCount: 1500 }],
    ["no total", { promptTokenCount: 1000, candidatesTokenCount: 100 }],
    ["a null prompt count", { promptTokenCount: null, totalTokenCount: 1500 }],
    ["a string count", { promptTokenCount: "1000", totalTokenCount: 1500 }],
    ["a total below the prompt", { promptTokenCount: 1000, totalTokenCount: 900 }],
    [
      "more cached tokens than prompt tokens",
      { promptTokenCount: 10, cachedContentTokenCount: 20, totalTokenCount: 30 },
    ],
  ])("flags %s as an accounting problem, never as zero tokens", async (_, usageMetadata) => {
    const result = await generate(answer({ usageMetadata }));
    expect(accountingProblem(result, argon, pricingFor)).toMatch(/invalid token count/);
  });

  it("flags a response from a model that wasn't requested", async () => {
    const result = await generate(answer({ modelVersion: "gemini-3.8-flash" }));
    expect(accountingProblem(result, argon, pricingFor)).toMatch(/wasn't requested/);
  });

  it.each([
    ["MAX_TOKENS", "max_tokens", null],
    ["CONTINUATION", "max_tokens", null],
    ["SAFETY", "refusal", "SAFETY"],
    ["RECITATION", "refusal", "RECITATION"],
    ["OTHER", "refusal", "OTHER"],
    [undefined, "refusal", "NO_FINISH_REASON"],
  ])(
    "maps finishReason %s to %s, so an abnormal stop is never served",
    async (finishReason, stopReason, category) => {
      const result = await generate(
        answer({ candidates: [{ ...answer().candidates![0]!, finishReason }] }),
      );
      expect(result).toMatchObject({ stopReason, refusalCategory: category });
    },
  );

  it("reports a blocked prompt, or a response with no candidate, as a refusal", async () => {
    const blocked = await generate(
      answer({ candidates: undefined, promptFeedback: { blockReason: "PROHIBITED_CONTENT" } }),
    );
    expect(blocked).toMatchObject({
      stopReason: "refusal",
      refusalCategory: "PROHIBITED_CONTENT",
      text: "",
    });
    const empty = await generate(answer({ candidates: [] }));
    expect(empty).toMatchObject({ stopReason: "refusal", refusalCategory: "NO_CANDIDATES" });
  });
});

describe("the Gemini adapter's failures", () => {
  it.each([
    [429, true],
    [500, true],
    [503, true],
    [400, false],
    [403, false],
  ])("maps HTTP %i to a ProviderError (retryable: %s)", async (status, retryable) => {
    const error = await model(replying({ error: { message: "nope" } }, status))
      .generate(request)
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ProviderError);
    expect(error).toMatchObject({ status, retryable });
  });

  it("maps a network failure to a retryable ProviderError", async () => {
    const fetchFn = vi.fn<typeof fetch>(async () => {
      throw new TypeError("fetch failed");
    });
    const error = await model(fetchFn)
      .generate(request)
      .catch((e: unknown) => e);
    expect(error).toMatchObject({ name: "ProviderError", retryable: true });
  });

  it("maps a body that stalls after the headers to a non-retryable ProviderTimeoutError", async () => {
    const error = await model(stalledBody(), 50)
      .generate(request)
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ProviderTimeoutError);
    expect((error as ProviderTimeoutError).retryable).toBe(false);
  }, 2000);

  it("keeps a caller's cancellation a cancellation", async () => {
    const controller = new AbortController();
    const pending = model(stalledBody(), 10_000).generate({
      ...request,
      signal: controller.signal,
    });
    setTimeout(() => controller.abort(), 20);
    const error = await pending.catch((e: unknown) => e);
    expect(error).not.toBeInstanceOf(ProviderError);
    expect((error as Error).name).toBe("AbortError");
  }, 2000);

  it.each([
    ["isn't JSON", async () => new Response("{not json")],
    ["is JSON null", async () => Response.json(null)],
    ["has an unreadable shape", async () => Response.json({ candidates: "nope" })],
  ])("treats an accepted response that %s as one whose cost is unknown", async (_, respond) => {
    const error = await model(vi.fn<typeof fetch>(respond))
      .generate(request)
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ProviderResponseError);
    expect(error).toMatchObject({ costUnknown: true, retryable: false });
  });
});

describe("dated prices", () => {
  it("refuses a price after its last valid day instead of guessing the new one", () => {
    expect(pricingFor(ARGON, new Date("2026-11-30T23:00:00Z")).inputPerMTok).toBe(2);
    expect(() => pricingFor(ARGON, new Date("2026-12-01T00:00:00Z"))).toThrow(/expired/);
  });

  it.each(["gemini-3.8-flash", "gemini-3.6-flash"])(
    "uses the recorded December price for %s and fails closed at the UTC cutoff",
    (model) => {
      expect(pricingFor(model, new Date("2026-12-31T23:59:59.999Z")).inputPerMTok).toBe(0.75);
      expect(() => pricingFor(model, new Date("2027-01-01T00:00:00.000Z"))).toThrow(
        `The price for "${model}" expired after 2026-12-31`,
      );
    },
  );
});

describe("the Gemini adapter and output schemas", () => {
  it("has no structured output, and refuses a schema before sending anything", async () => {
    const fetchFn = vi.fn<typeof fetch>();
    const chat = model(fetchFn);
    expect(chat.structuredOutput).toBeUndefined();
    const request = { system: "rules", userMessage: "question", outputSchema: { type: "object" } };
    await expect(chat.countInputTokens(request)).rejects.toThrow(/doesn't take an output schema/);
    await expect(chat.generate(request)).rejects.toThrow(/doesn't take an output schema/);
    expect(fetchFn).not.toHaveBeenCalled();
  });
});
