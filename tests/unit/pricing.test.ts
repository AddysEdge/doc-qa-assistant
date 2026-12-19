import { describe, expect, it } from "vitest";
import { accountingProblem, budgetedChatCall } from "../../src/lib/answer/answer";
import { pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import type { ChatResult } from "../../src/lib/llm/chat";
import { createFakeChat } from "../helpers/fake-chat";

describe("Claude 5.5 list prices (platform.claude.com pricing page, read 2026-10-23)", () => {
  it("prices Haiku 5.5 at its rates for prompts up to 100,000 tokens, and Sonnet 5.5", () => {
    expect(pricingFor("claude-haiku-5-5")).toMatchObject({
      inputPerMTok: 0.1,
      outputPerMTok: 0.5,
      cacheWritePerMTok: 0.125,
      cacheReadPerMTok: 0.01,
      maxPromptTokens: 100_000,
    });
    expect(pricingFor("claude-sonnet-5-5")).toMatchObject({
      inputPerMTok: 2,
      outputPerMTok: 10,
      cacheWritePerMTok: 2.5,
      cacheReadPerMTok: 0.1,
    });
  });
});

describe("Haiku 5.5's 100,000-token pricing threshold", () => {
  const haiku = (countedTokens: number) => {
    const fake = createFakeChat(() => ({ text: "ok" }));
    const chat = {
      ...fake.chat,
      model: "claude-haiku-5-5",
      async countInputTokens() {
        fake.stats.counts++;
        return countedTokens;
      },
    };
    return { chat, stats: fake.stats };
  };

  it("refuses a prompt over the priced range before anything is reserved or generated", async () => {
    const { chat, stats } = haiku(120_000);
    const guard = new SpendGuard(1);
    const error = await budgetedChatCall(
      chat,
      { system: "s", userMessage: "u" },
      { budget: guard, priceOf: pricingFor, label: "answer" },
    ).catch((e) => e);
    expect(error).toMatchObject({ name: "AnswerError", code: "prompt_too_large" });
    expect(stats.generates).toBe(0);
    expect(guard.reservedUsd).toBe(0);
    expect(guard.spentUsd).toBe(0);
  });

  it("can't account for a response whose prompt, cache included, went over it", () => {
    const usage = (input: number, cacheRead: number) => [
      {
        kind: "message",
        model: "claude-haiku-5-5",
        inputTokens: input,
        outputTokens: 100,
        cacheCreationInputTokens: 0,
        cacheReadInputTokens: cacheRead,
      },
    ];
    const result = (input: number, cacheRead = 0): ChatResult => ({
      text: "x",
      stopReason: "end_turn",
      refusalCategory: null,
      servedBy: "claude-haiku-5-5",
      usage: usage(input, cacheRead),
    });
    const chat = { model: "claude-haiku-5-5", fallbackModel: null };
    expect(accountingProblem(result(8_000), chat, pricingFor)).toBeNull();
    expect(accountingProblem(result(60_000, 50_000), chat, pricingFor)).toMatch(/100,000/);
  });
});
