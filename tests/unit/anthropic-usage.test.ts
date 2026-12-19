// Regression tests from the second M3 hardening review: missing Anthropic usage must not become
// zero tokens. The valid-response and API-error-event tests pin behavior that must not change;
// the others failed before the fix.
import { describe, expect, it } from "vitest";
import { accountingProblem } from "../../src/lib/answer/answer";
import { pricingFor } from "../../src/lib/cost/pricing";
import { createAnthropicChatModel } from "../../src/lib/llm/anthropic";
import type { ChatResult, ChatUsageEntry } from "../../src/lib/llm/chat";
import { ProviderError, ProviderResponseError } from "../../src/lib/llm/errors";
import { answerStream, messageStart, sse } from "../helpers/anthropic-sse";

const chatFor = (body: string) =>
  createAnthropicChatModel({
    apiKey: "k",
    model: "claude-opus-5-5",
    fallbackModel: null,
    maxTokens: 4000,
    effort: "medium",
    timeoutMs: 5000,
    fetchFn: async () => new Response(body, { headers: { "content-type": "text/event-stream" } }),
  });

const request = { system: "rules", userMessage: "question" };
const opus = { model: "claude-opus-5-5", fallbackModel: null };

describe("missing Anthropic usage, through the production adapter", () => {
  it.each([
    ["an empty usage object", {}, {}],
    ["a null input count", { input_tokens: null, output_tokens: 1 }, { output_tokens: 5 }],
    ["a missing output count", { input_tokens: 1000 }, {}],
  ])("flags %s as an accounting problem", async (_, startUsage, deltaUsage) => {
    const result = await chatFor(answerStream(startUsage, deltaUsage)).generate(request);
    expect(accountingProblem(result, opus, pricingFor)).toMatch(/invalid token count/);
  });

  it("reports a response with no usage at all as one whose cost is unknown", async () => {
    const error = await chatFor(answerStream("absent", "absent"))
      .generate(request)
      .catch((e: unknown) => e);
    expect(error).toMatchObject({ name: "ProviderResponseError", costUnknown: true });
  });

  it("keeps an error event from the API a plain ProviderError, not an unknown cost", async () => {
    const body = sse([
      messageStart({ input_tokens: 1000, output_tokens: 1 }),
      { type: "error", error: { type: "overloaded_error", message: "Overloaded" } },
    ]);
    const error = await chatFor(body)
      .generate(request)
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ProviderError);
    expect(error).not.toBeInstanceOf(ProviderResponseError);
  });

  it("still accepts a valid response whose optional cache counts are null or absent", async () => {
    for (const startUsage of [
      { input_tokens: 1000, output_tokens: 1 },
      {
        input_tokens: 1000,
        output_tokens: 1,
        cache_creation_input_tokens: null,
        cache_read_input_tokens: null,
      },
    ]) {
      const result = await chatFor(answerStream(startUsage, { output_tokens: 100 })).generate(
        request,
      );
      expect(accountingProblem(result, opus, pricingFor)).toBeNull();
      expect(result.usage[0]).toMatchObject({
        inputTokens: 1000,
        outputTokens: 100,
        cacheReadInputTokens: 0,
      });
    }
  });
});

describe("accountingProblem", () => {
  it("catches an undefined token count", () => {
    const usage = [
      {
        kind: "message",
        model: "claude-opus-5-5",
        inputTokens: undefined,
        outputTokens: 100,
        cacheCreationInputTokens: 0,
        cacheReadInputTokens: 0,
      } as unknown as ChatUsageEntry,
    ];
    const result: ChatResult = {
      text: "x",
      stopReason: "end_turn",
      refusalCategory: null,
      servedBy: "claude-opus-5-5",
      usage,
    };
    expect(accountingProblem(result, opus, pricingFor)).toMatch(/inputTokens/);
  });
});
