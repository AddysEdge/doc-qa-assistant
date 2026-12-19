// What a verdict's calls used, cost and took, recorded beside it (metadata only; scoring and the
// judge's identity don't change). Fake models: no request leaves the process.
import { describe, expect, it } from "vitest";
import { chatCostUsd, pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import {
  judgeAnswer,
  judgeMetadataOf,
  judgmentCallMetadata,
  RUBRIC_V1,
  type JudgeInput,
} from "../../src/lib/eval/judge";
import type { JudgmentRecord } from "../../src/lib/eval/store";
import type { ChatRequest, ChatResult } from "../../src/lib/llm/chat";
import { ProviderError } from "../../src/lib/llm/errors";
import { createFakeChat } from "../helpers/fake-chat";

const input: JudgeInput = {
  question: "Q?",
  keyPoints: ["K"],
  sentences: [{ text: "T [S1].", passages: [{ id: "S1", content: "P" }] }],
};
const VERDICT = JSON.stringify({
  rubric: "v1",
  key_points: [{ index: 0, present: true }],
  sentences: [{ index: 0, supported: true }],
});
type Step = Partial<ChatResult> | Error;
const judgeOf = (steps: Step[]) =>
  createFakeChat((_: ChatRequest, call: number) => {
    const step = steps[Math.min(call, steps.length) - 1]!;
    if (step instanceof Error) throw step;
    return step;
  });
const status503 = () => new ProviderError("Gemini returned 503", 503, true);
const judge = (steps: Step[]) => {
  const fake = judgeOf(steps);
  const guard = new SpendGuard(1);
  const run = () =>
    judgeAnswer(input, {
      judge: { chat: fake.chat, rubric: RUBRIC_V1 },
      budget: guard,
      priceOf: pricingFor,
      backoffMs: () => 0,
    });
  return { fake, guard, run };
};

describe("judgeAnswer's call metadata", () => {
  it("records the provider's usage, the calls sent, the times and both cost figures", async () => {
    const { guard, run } = judge([{ text: VERDICT }]);
    const judged = await run();
    expect(judged).toMatchObject({ attempts: 1, generationAttempts: 1, tokenCountAttempts: 1 });
    expect(judged.usage).toEqual([
      expect.objectContaining({ model: "claude-opus-5-5", inputTokens: 1000, outputTokens: 100 }),
    ]);
    expect(judged.costUsd).toBeCloseTo(chatCostUsd(judged.usage, pricingFor), 12);
    expect(judged.countedUsd).toBeCloseTo(guard.spentUsd, 9);
    const { countMs, generationMs, totalMs } = judged.timings;
    expect(Math.min(countMs, generationMs, totalMs)).toBeGreaterThanOrEqual(0);
    expect(totalMs).toBeGreaterThanOrEqual(countMs + generationMs - 1);
  });

  it("counts a provider retry as a generation attempt but not a parse attempt", async () => {
    const { fake, run } = judge([status503(), { text: VERDICT }]);
    const judged = await run();
    expect(fake.stats.generates).toBe(2);
    expect(judged).toMatchObject({ attempts: 1, generationAttempts: 2, tokenCountAttempts: 1 });
    expect(judged.usage).toHaveLength(1); // the failed attempt reported no usage
    expect(judged.countedUsd).toBeGreaterThan(judged.costUsd); // it counted at its reservation
  });

  it("counts a malformed reply's second call in both, with the usage of each reply", async () => {
    const { run } = judge([{ text: "not json" }, { text: VERDICT }]);
    const judged = await run();
    expect(judged).toMatchObject({ attempts: 2, generationAttempts: 2, tokenCountAttempts: 2 });
    expect(judged.usage).toHaveLength(2);
    expect(judged.costUsd).toBeCloseTo(chatCostUsd(judged.usage, pricingFor), 12);
  });

  it("keeps the metadata of a verdict that was unusable twice", async () => {
    const { run } = judge([{ text: "not json" }]);
    const error = await run().catch((e) => e);
    expect(error).toMatchObject({ name: "JudgeError" });
    expect(judgeMetadataOf(error)).toMatchObject({
      attempts: 2,
      generationAttempts: 2,
      tokenCountAttempts: 2,
      usage: [expect.anything(), expect.anything()],
    });
  });

  it("keeps what's known of a verdict whose calls all failed: attempts and counted cost, no usage", async () => {
    const { guard, run } = judge([status503()]);
    const error = await run().catch((e) => e);
    expect(error).toBeInstanceOf(ProviderError);
    const metadata = judgeMetadataOf(error)!;
    expect(metadata).toMatchObject({
      attempts: 1,
      generationAttempts: 3,
      tokenCountAttempts: 1,
      usage: [],
    });
    expect(metadata.costUsd).toBe(0);
    expect(metadata.countedUsd).toBeCloseTo(guard.spentUsd, 9);
    expect(metadata.countedUsd).toBeGreaterThan(0);
  });
});

describe("judgmentCallMetadata", () => {
  it("reads a record made before the metadata existed as unknown, never as zero", () => {
    const historical: JudgmentRecord = {
      status: "done",
      inputHash: "h",
      costUsd: 0.0037,
      countedUsd: 0.0037,
      attempts: 1,
    };
    expect(judgmentCallMetadata(historical)).toEqual({
      known: false,
      usage: null,
      generationAttempts: null,
      tokenCountAttempts: null,
      parseAttempts: 1,
      timings: null,
      costUsd: 0.0037,
      countedUsd: 0.0037,
    });
    expect(judgmentCallMetadata({ status: "error", inputHash: "h", error: "x" })).toMatchObject({
      known: false,
      parseAttempts: null,
      costUsd: null,
      countedUsd: null,
    });
  });
});
