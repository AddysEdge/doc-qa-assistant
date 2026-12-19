// One verdict under the schema judge, on fake models: the input's schema travels with the token
// count and every generation, the reply is read by the protocol alone, and a reply that isn't
// exactly the contract is unusable, never repaired. Accounting, cancellation and private capture
// work as they do for every judge. No request leaves the process.
import { describe, expect, it } from "vitest";
import { AnswerError } from "../../src/lib/answer/answer";
import { DispatchGate, DispatchRefusedError } from "../../src/lib/cost/dispatch-gate";
import { chatCostUsd, pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { canonicalJson, sha256 } from "../../src/lib/eval/dataset";
import {
  judgeAnswer,
  JudgeError,
  judgeMetadataOf,
  parserPolicyIdentity,
  PROSE_PREFIX_PARSER,
  RUBRIC_V2_SCHEMA,
  SCHEMA_PROTOCOL,
  type JudgeInput,
  type JudgeReply,
} from "../../src/lib/eval/judge";
import { verdictSchema } from "../../src/lib/eval/verdict-schema";
import type { ChatRequest, ChatResult } from "../../src/lib/llm/chat";
import { ProviderError } from "../../src/lib/llm/errors";
import { createFakeChat } from "../helpers/fake-chat";

const input: JudgeInput = {
  question: "Q?",
  keyPoints: ["K one", "K two"],
  answer: "- T [S1].\n\n```\nSELECT 1;\n```",
  sentences: [{ text: "T [S1].", passages: [{ id: "S1", content: "P" }] }],
};
const VALID = JSON.stringify({
  rubric: "v2-schema",
  key_points: { K0: true, K1: false },
  sentences: { S0: true },
});
const schema = verdictSchema(input, "v2-schema");

type Step = Partial<ChatResult> | Error;
function run(steps: Step[], over: { signal?: AbortSignal; budget?: SpendGuard } = {}) {
  const fake = createFakeChat(
    (_: ChatRequest, call: number) => {
      const step = steps[Math.min(call, steps.length) - 1]!;
      if (step instanceof Error) throw step;
      return step;
    },
    { structuredOutput: true },
  );
  const guard = over.budget ?? new SpendGuard(1);
  const replies: JudgeReply[] = [];
  const judged = judgeAnswer(input, {
    judge: { chat: fake.chat, rubric: RUBRIC_V2_SCHEMA },
    budget: guard,
    priceOf: pricingFor,
    backoffMs: () => 0,
    ...(over.signal && { signal: over.signal }),
    capture: (reply) => {
      replies.push(reply);
    },
  });
  return { fake, guard, judged, replies };
}

const unusable = async (steps: Step[], problem: RegExp) => {
  const { judged, fake, replies } = run(steps);
  const err = await judged.catch((e: unknown) => e);
  expect(err).toBeInstanceOf(JudgeError);
  expect((err as Error).message).toMatch(problem);
  expect(fake.stats.generates).toBe(2); // one more call, then it's unusable
  expect(replies.map((r) => r.parseProblem)).toEqual([expect.any(String), expect.any(String)]);
  return err;
};

describe("judgeAnswer under the schema protocol", () => {
  it("sends the input's schema with the token count and the generation", async () => {
    const { fake, judged } = run([{ text: VALID }]);
    await judged;
    expect(fake.stats.countRequests).toHaveLength(1);
    expect(fake.stats.countRequests[0]!.outputSchema).toEqual(schema);
    expect(fake.stats.requests).toHaveLength(1);
    expect(fake.stats.requests[0]!.outputSchema).toEqual(schema);
    expect(fake.stats.requests[0]!.system).toBe(RUBRIC_V2_SCHEMA.system);
  });

  it("sends it again with a second call after an unusable reply", async () => {
    const { fake, judged } = run([{ text: "not json" }, { text: VALID }]);
    await judged;
    expect(fake.stats.countRequests.map((r) => r.outputSchema)).toEqual([schema, schema]);
    expect(fake.stats.requests.map((r) => r.outputSchema)).toEqual([schema, schema]);
  });

  it("returns the normalized verdict, with its protocol as provenance", async () => {
    const { judged } = run([{ text: VALID }]);
    expect(await judged).toMatchObject({
      verdict: {
        rubric: "v2-schema",
        key_points: [
          { index: 0, present: true },
          { index: 1, present: false },
        ],
        sentences: [{ index: 0, supported: true }],
      },
      parser: {
        policy: "verdict-schema-1",
        fingerprint: parserPolicyIdentity(SCHEMA_PROTOCOL),
        path: "schema",
      },
      attempts: 1,
      generationAttempts: 1,
      tokenCountAttempts: 1,
    });
  });

  it("keeps the same usage accounting as any judge", async () => {
    const { guard, judged } = run([{ text: VALID }]);
    const result = await judged;
    expect(result.costUsd).toBeCloseTo(chatCostUsd(result.usage, pricingFor), 12);
    expect(result.countedUsd).toBeCloseTo(guard.spentUsd, 9);
  });

  it.each([
    ["prose around the verdict", `Here.\n${VALID}`, /not exactly one JSON value/],
    ["two objects", `${VALID}\n${VALID}`, /not exactly one JSON value/],
    ["a misnamed field", VALID.replace('"sentences"', '" sentences"'), /unexpected field/],
    ["an extra decision", VALID.replace('"K1":false', '"K1":false,"K2":true'), /unexpected field/],
    ["a missing decision", VALID.replace(',"K1":false', ""), /missing "K1"/],
    ["a wrong type", VALID.replace('"S0":true', '"S0":"yes"'), /non-boolean "S0"/],
    ["a truncated object", VALID.slice(0, -3), /not exactly one JSON value/],
  ])("treats %s as unusable, twice, and repairs nothing", async (_, text, problem) => {
    await unusable([{ text }], problem);
  });

  it("uses the second reply when it's exact, and keeps both privately", async () => {
    const { judged, replies } = run([{ text: `Notes.\n${VALID}` }, { text: VALID }]);
    expect(await judged).toMatchObject({ attempts: 2, generationAttempts: 2 });
    expect(replies.map((r) => r.parseProblem)).toEqual([expect.any(String), null]);
    expect(replies.map((r) => r.text)).toEqual([`Notes.\n${VALID}`, VALID]);
    expect(replies[0]!.outputSchemaSha256).toBe(sha256(canonicalJson(schema)));
  });

  it("never reads a truncated reply, even when its text would pass", async () => {
    await unusable([{ text: VALID, stopReason: "max_tokens" }], /stopped: max_tokens/);
  });

  it("never reads a refusal, even when its text would pass", async () => {
    await unusable(
      [{ text: VALID, stopReason: "refusal", refusalCategory: "cyber" }],
      /stopped: refusal/,
    );
  });

  it("rejects a reply of two text blocks", async () => {
    await unusable([{ text: VALID, blocks: ["text", "text"] }], /2 text blocks/);
  });

  it("keeps what an unusable verdict's calls used and cost", async () => {
    const err = await unusable([{ text: "not json" }], /unusable twice/);
    const metadata = judgeMetadataOf(err)!;
    expect(metadata).toMatchObject({ attempts: 2, generationAttempts: 2, tokenCountAttempts: 2 });
    expect(metadata.usage).toHaveLength(2);
    expect(metadata.costUsd).toBeGreaterThan(0);
  });

  it("stops on a response whose cost can't be known", async () => {
    const usage = [
      {
        kind: "message",
        model: "claude-opus-5-5",
        inputTokens: Number.NaN,
        outputTokens: 1,
        cacheCreationInputTokens: 0,
        cacheReadInputTokens: 0,
      },
    ];
    const { judged, fake } = run([{ text: VALID, usage }]);
    const err = await judged.catch((e: unknown) => e);
    expect(err).toBeInstanceOf(AnswerError);
    expect((err as AnswerError).code).toBe("accounting_error");
    expect(fake.stats.generates).toBe(1);
  });

  it("sends nothing when cancelled first", async () => {
    const controller = new AbortController();
    controller.abort(new Error("cancelled"));
    const { judged, fake } = run([{ text: VALID }], { signal: controller.signal });
    await expect(judged).rejects.toThrow();
    expect(fake.stats.generates).toBe(0);
  });

  it("refuses, sending nothing, on a model that can't enforce the schema", async () => {
    const fake = createFakeChat(() => ({ text: VALID }));
    await expect(
      judgeAnswer(input, {
        judge: { chat: fake.chat, rubric: RUBRIC_V2_SCHEMA },
        budget: new SpendGuard(1),
        priceOf: pricingFor,
      }),
    ).rejects.toThrow(/enforces a response schema/);
    expect(fake.stats.counts + fake.stats.generates).toBe(0);
  });

  it("refuses, sending nothing, a free-text parser on the schema rubric", async () => {
    const fake = createFakeChat(() => ({ text: VALID }), { structuredOutput: true });
    await expect(
      judgeAnswer(input, {
        judge: { chat: fake.chat, rubric: RUBRIC_V2_SCHEMA, parser: PROSE_PREFIX_PARSER },
        budget: new SpendGuard(1),
        priceOf: pricingFor,
      }),
    ).rejects.toThrow(/only/);
    expect(fake.stats.counts + fake.stats.generates).toBe(0);
  });

  it("counts every attempt against an invocation's ceilings", async () => {
    const gate = new DispatchGate({ maxGenerationCalls: 1, maxTokenCountCalls: 1 });
    const fake = createFakeChat(() => ({ text: "not json" }), { structuredOutput: true });
    const err = await judgeAnswer(input, {
      judge: { chat: gate.wrap(fake.chat), rubric: RUBRIC_V2_SCHEMA },
      budget: new SpendGuard(1),
      priceOf: pricingFor,
    }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(DispatchRefusedError);
    expect(fake.stats.generates).toBe(1);
    expect(fake.stats.counts).toBe(1);
  });

  it("retries a retryable provider failure with the schema, and counts it", async () => {
    const { fake, judged } = run([new ProviderError("529", 529, true), { text: VALID }]);
    expect(await judged).toMatchObject({ attempts: 1, generationAttempts: 2 });
    expect(fake.stats.requests.map((r) => r.outputSchema)).toEqual([schema, schema]);
  });
});
