// The schema judge end to end, through the production Anthropic adapter on a fake network and the
// test database: the schema on both endpoints, the judge's settings, no hidden SDK retry, the
// stops (400, 402, 429), the ceilings, private capture, resuming, and the old judge's verdicts
// staying out of it. No request leaves the process.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import type { AnswerOutcome } from "../../src/lib/answer/answer";
import { ANSWER_UNITS_SCHEMA } from "../../src/lib/answer/protocol";
import { DispatchGate, stopStatusesWithSchema } from "../../src/lib/cost/dispatch-gate";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard, stackBudgets } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { runCallSummary } from "../../src/lib/eval/call-summary";
import { buildLock } from "../../src/lib/eval/dataset";
import { readEvalConfig } from "../../src/lib/eval/eval-config";
import { CONFIGS } from "../../src/lib/eval/experiments";
import {
  judgeId,
  judgeInputFor,
  judgeInputHash,
  parserPolicyIdentity,
  PROSE_PREFIX_PARSER,
  RUBRIC_V2,
  RUBRIC_V2_SCHEMA,
  SCHEMA_PROTOCOL,
  type Judge,
  type JudgeReply,
} from "../../src/lib/eval/judge";
import { createJudgeChat } from "../../src/lib/eval/judge-model";
import { buildPacket, type LabelTask } from "../../src/lib/eval/labels";
import { pendingWork, runEval, scoreRun, type EvalDeps } from "../../src/lib/eval/runner";
import { EvalStore, type JudgmentRecord } from "../../src/lib/eval/store";
import { judgeCalibration, pendingCalibration } from "../../src/lib/eval/validation";
import { verdictSchema } from "../../src/lib/eval/verdict-schema";
import { ingestPages } from "../../src/lib/ingest/ingest";
import { createAnthropicChatModel } from "../../src/lib/llm/anthropic";
import { sse } from "../helpers/anthropic-sse";
import { outcome, source } from "../helpers/eval-outcomes";
import { factItems } from "../helpers/eval-validation";
import { createFakeChat } from "../helpers/fake-chat";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
let pool: pg.Pool;
let store: EvalStore;

type Step = "ok" | number | "misnamed" | "prose" | "truncated" | "refusal" | "no-usage";
interface Seen {
  kind: "count" | "message";
  key: string | null;
  beta: string | null;
  body: Record<string, unknown>;
}

const reply = (decisions: { rubric: string; keyPoints: number; sentences: number }) =>
  JSON.stringify({
    rubric: decisions.rubric,
    key_points: Object.fromEntries(
      Array.from({ length: decisions.keyPoints }, (_, i) => [`K${i}`, true]),
    ),
    sentences: Object.fromEntries(
      Array.from({ length: decisions.sentences }, (_, i) => [`S${i}`, true]),
    ),
  });

function stream(text: string, stop: string, usage: boolean, model = "claude-sonnet-5-5") {
  const message: Record<string, unknown> = {
    id: "msg_1",
    type: "message",
    role: "assistant",
    model,
    content: [],
    stop_reason: null,
    stop_sequence: null,
    stop_details: null,
  };
  if (usage)
    message.usage = {
      input_tokens: 1500,
      output_tokens: 1,
      cache_creation_input_tokens: 0,
      cache_read_input_tokens: 0,
    };
  const delta: Record<string, unknown> = {
    type: "message_delta",
    delta: { stop_reason: stop, stop_sequence: null },
  };
  if (usage) delta.usage = { output_tokens: 200 };
  return sse([
    { type: "message_start", message },
    { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
    { type: "content_block_delta", index: 0, delta: { type: "text_delta", text } },
    { type: "content_block_stop", index: 0 },
    delta,
    { type: "message_stop" },
  ]);
}

/** Anthropic on a fake fetch, sizing each reply to the schema the request sent. */
function anthropicNetwork(script: { count?: readonly Step[]; message?: readonly Step[] } = {}) {
  const calls = { count: 0, message: 0 };
  const seen: Seen[] = [];
  const fetchFn = vi.fn<typeof fetch>(async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const body = JSON.parse((init?.body as string) ?? "{}") as Record<string, unknown>;
    const kind = url.includes("/count_tokens") ? "count" : "message";
    const n = ++calls[kind];
    const headers = new Headers(init?.headers);
    seen.push({ kind, key: headers.get("x-api-key"), beta: headers.get("anthropic-beta"), body });
    const steps = script[kind] ?? ["ok"];
    const step = steps[Math.min(n, steps.length) - 1]!;
    if (typeof step === "number")
      return Response.json(
        { type: "error", error: { type: "invalid_request_error", message: `status ${step}` } },
        { status: step },
      );
    if (kind === "count") return Response.json({ input_tokens: 1500 });
    const format = (body.output_config as { format: { schema: never } }).format;
    const { properties } = format.schema as {
      properties: Record<string, { const?: string; properties?: object }>;
    };
    const valid = reply({
      rubric: properties.rubric!.const!,
      keyPoints: Object.keys(properties.key_points!.properties!).length,
      sentences: Object.keys(properties.sentences!.properties!).length,
    });
    const text =
      step === "misnamed"
        ? valid.replace('"sentences"', '" sentences"')
        : step === "prose"
          ? `Here.\n${valid}`
          : step === "truncated"
            ? valid.slice(0, 20)
            : valid;
    const stop = step === "truncated" ? "max_tokens" : step === "refusal" ? "refusal" : "end_turn";
    return new Response(stream(text, stop, step !== "no-usage"), {
      headers: { "content-type": "text/event-stream" },
    });
  });
  return { fetchFn, calls, seen };
}

const items = factItems(1).map((item) => ({
  ...item,
  expected_key_points: [`${item.expected_key_points[0]}`, "another point"],
}));
const lock = buildLock(items, [items[0]!.id], "seed", new Date("2026-10-20T00:00:00Z"), []);
const config = { ...CONFIGS.baseline!, corpus: "test" };
const plan = { items, fixtures: [], lock, config, repetitions: [1] };

/** The judge exactly as the scripts build it, on the fake network. */
function schemaJudge(fetchFn: typeof fetch): Judge {
  return {
    chat: createJudgeChat(
      readEvalConfig({
        ANTHROPIC_API_KEY: "judge-key",
        EVAL_JUDGE_PROVIDER: "anthropic",
        EVAL_JUDGE_MODEL: "claude-sonnet-5-5",
        EVAL_JUDGE_THINKING: "medium",
      }),
      { geminiTier: "free", timeoutMs: 5000, pool, fetchFn },
    ),
    rubric: RUBRIC_V2_SCHEMA,
    parser: SCHEMA_PROTOCOL,
  };
}

let tag = 0;
async function setup(network: ReturnType<typeof anthropicNetwork>, over: Partial<EvalDeps> = {}) {
  const budgetName = `schema-${++tag}`;
  await LedgerBudget.create(pool, budgetName, 5);
  const answerNet = vi.fn<typeof fetch>(async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    if (url.includes("/count_tokens")) return Response.json({ input_tokens: 1000 });
    const body = JSON.parse((init?.body as string) ?? "{}") as { messages: { content: string }[] };
    const fact = /<question>[^<]*?(fact-\d+)/.exec(body.messages[0]!.content)?.[1] ?? "fact-0";
    const text = JSON.stringify({
      kind: "answer",
      units: [
        { sentence: `Statement about ${fact}.`, sources: ["S1"], sql: "SELECT 1;" },
        { sentence: `Another statement about ${fact}.`, sources: ["S1"] },
      ],
    });
    return new Response(stream(text, "end_turn", true, "claude-haiku-5-5"), {
      headers: { "content-type": "text/event-stream" },
    });
  });
  const replies: { runId: string; item: string; inputHash: string; reply: JudgeReply }[] = [];
  const embed = createFakeEmbedder("fake-hash-v1");
  const deps: EvalDeps = {
    pool,
    store,
    embedder: embed.embedder,
    embedPricing: FREE,
    chat: createAnthropicChatModel({
      apiKey: "answer-key",
      model: "claude-haiku-5-5",
      fallbackModel: null,
      maxTokens: 4000,
      effort: "medium",
      timeoutMs: 5000,
      fetchFn: answerNet,
    }),
    judge: schemaJudge(network.fetchFn),
    priceOf: pricingFor,
    budgetFor: () => stackBudgets([new SpendGuard(0.6), new LedgerBudget(pool, budgetName)]),
    retryBackoffMs: () => 0,
    stopOnStatus: stopStatusesWithSchema("paid"),
    providerTier: "paid",
    judgeProviderTier: "paid",
    answerProvider: "anthropic",
    judgeProvider: "anthropic",
    captureJudgeReply: async (runId, item, inputHash, r) => {
      replies.push({ runId, item: item.id, inputHash, reply: r });
    },
    ...over,
  };
  return { deps, answerNet, replies, budgetName };
}

/** Answers saved first, with no judge, so the judging run sends no answer call. */
async function withAnswers(s: Awaited<ReturnType<typeof setup>>) {
  const { runs, stoppedBy } = await runEval(plan, {
    ...s.deps,
    judge: null,
    maxGenerationCalls: undefined,
    maxTokenCountCalls: undefined,
  });
  const answers = await store.answers(runs[0]!.runId);
  const failed = [...answers.values()].filter((a) => a.status !== "done").map((a) => a.error);
  expect({ stoppedBy, failed, answers: answers.size }).toEqual({
    stoppedBy: null,
    failed: [],
    answers: items.length,
  });
  s.answerNet.mockClear();
  return runs[0]!.runId;
}

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 6 });
  store = new EvalStore(pool);
  const client = await pool.connect();
  try {
    const { rows } = await client.query<{ db: string }>("SELECT current_database() AS db");
    if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
    await client.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
    await runMigrations(client, path.resolve("db/migrations"));
    const report = await ingestPages({
      client,
      corpus: "test",
      baseUrl: FIXTURE_BASE_URL,
      pages: FIXTURE_PAGES.map(fixturePage),
      embedder: createFakeEmbedder("fake-hash-v1").embedder,
      pricing: FREE,
      guard: new SpendGuard(1),
    });
    if (report.stopped) throw new Error(report.stopped);
  } finally {
    client.release();
  }
});

beforeEach(async () => {
  await pool.query("TRUNCATE eval_runs, eval_answers, eval_judgments, quota_dispatches");
});

afterAll(async () => {
  await pool?.end();
});

describe("the schema judge on the production adapter", () => {
  it("sends each input's schema to both endpoints, with the judge's settings unchanged", async () => {
    const network = anthropicNetwork();
    const s = await setup(network);
    const runId = await withAnswers(s);
    const { stoppedBy, calls } = await runEval(plan, s.deps);
    expect(stoppedBy).toBeNull();
    expect(s.answerNet).not.toHaveBeenCalled(); // no answer call: only verdicts
    expect(calls).toEqual({ generation: items.length, tokenCount: items.length });

    const answers = await store.answers(runId);
    const schemas = items.map((item) =>
      verdictSchema(
        judgeInputFor(item, answers.get(item.id)!.outcome!, RUBRIC_V2_SCHEMA),
        "v2-schema",
      ),
    );
    const counted = network.seen.filter((c) => c.kind === "count");
    const sent = network.seen.filter((c) => c.kind === "message");
    expect(counted.map((c) => c.body.output_config)).toEqual(
      schemas.map((schema) => ({ format: { type: "json_schema", schema } })),
    );
    expect(sent.map((c) => c.body.output_config)).toEqual(
      schemas.map((schema) => ({ effort: "medium", format: { type: "json_schema", schema } })),
    );
    for (const call of sent) {
      expect(call.key).toBe("judge-key");
      expect(call.body).toMatchObject({ model: "claude-sonnet-5-5", max_tokens: 8192 });
      expect(call.body.system).toBe(RUBRIC_V2_SCHEMA.system);
      expect(call.body.fallbacks).toBeUndefined();
      expect(call.body.thinking).toBeUndefined();
      expect(call.body.temperature).toBeUndefined();
    }
    // The full served answer goes to the judge, SQL included.
    const firstMessage = (sent[0]!.body.messages as { content: string }[])[0]!.content;
    expect(firstMessage).toContain("SELECT 1;");
    expect(firstMessage).toContain("<sentences>");
  });

  it("stores the normalized verdict with the protocol's provenance, and scores it", async () => {
    const s = await setup(anthropicNetwork());
    const runId = await withAnswers(s);
    await runEval(plan, s.deps);
    const key = judgeId(s.deps.judge!);
    const judgments = await store.judgments(runId, key);
    const record = judgments.get(items[0]!.id)![0]!;
    expect(record).toMatchObject({
      status: "done",
      providerTier: "paid",
      provider: "anthropic",
      generationAttempts: 1,
      tokenCountAttempts: 1,
      parser: {
        policy: "verdict-schema-1",
        fingerprint: parserPolicyIdentity(SCHEMA_PROTOCOL),
        path: "schema",
      },
      verdict: {
        rubric: "v2-schema",
        key_points: [
          { index: 0, present: true },
          { index: 1, present: true },
        ],
        sentences: [
          { index: 0, supported: true },
          { index: 1, supported: true },
        ],
      },
    });
    const { aggregates } = await scoreRun(store, runId, items, key, "answer");
    expect(aggregates.unjudged).toBe(0);
    expect(await pendingWork(store, runId, items, key, "answer")).toEqual({
      answers: 0,
      verdicts: 0,
    });
  });

  it("makes no hidden SDK retry: one failed request is one fetch", async () => {
    const network = anthropicNetwork({ message: [400] });
    const s = await setup(network);
    await withAnswers(s);
    await runEval(plan, s.deps);
    expect(network.calls).toEqual({ count: 1, message: 1 });
  });
});

describe("what ends a schema judge run", () => {
  it.each([
    [400, "the token count"],
    [400, "the generation"],
    [402, "the generation"],
    [429, "the generation"],
  ])("a %s on %s stops everything, with nothing retried", async (status, where) => {
    const onCount = where === "the token count";
    const network = anthropicNetwork(onCount ? { count: [status] } : { message: [status] });
    const s = await setup(network);
    const runId = await withAnswers(s);
    const { stoppedBy, calls } = await runEval(plan, s.deps);
    expect(stoppedBy).toMatch(new RegExp(`provider returned ${status}`));
    expect(calls).toEqual({ generation: onCount ? 0 : 1, tokenCount: 1 });
    expect(network.calls).toEqual({ count: 1, message: onCount ? 0 : 1 });
    const judgments = await store.judgments(runId, judgeId(s.deps.judge!));
    expect([...judgments.values()].flat().map((j) => j.status)).toEqual(["error"]);
  });

  it("stops the judge's budget when a reply's usage can't be read", async () => {
    const network = anthropicNetwork({ message: ["no-usage"] });
    const s = await setup(network);
    await withAnswers(s);
    const { stoppedBy } = await runEval(plan, s.deps);
    expect(stoppedBy).toMatch(/usage|accounting|cost/i);
    expect(network.calls.message).toBe(1);
    const status = await LedgerBudget.status(pool, s.budgetName);
    expect(status?.stoppedReason).toEqual(expect.any(String));
  });

  it("ends at the ceiling, retries included, and resumes from where it stopped", async () => {
    const network = anthropicNetwork({ message: ["misnamed", "ok"] });
    const s = await setup(network, { maxGenerationCalls: 2, maxTokenCountCalls: 2 });
    const runId = await withAnswers(s);
    const first = await runEval(plan, s.deps);
    expect(first.stoppedBy).toMatch(/ceiling of 2 generation/);
    expect(first.calls).toEqual({ generation: 2, tokenCount: 2 });
    const key = judgeId(s.deps.judge!);
    expect((await pendingWork(store, runId, items, key, "answer")).verdicts).toBe(items.length - 1);
    const second = await runEval(plan, {
      ...s.deps,
      maxGenerationCalls: items.length,
      maxTokenCountCalls: items.length,
    });
    expect(second.stoppedBy).toBeNull();
    expect(second.calls.generation).toBe(items.length - 1);
    expect((await pendingWork(store, runId, items, key, "answer")).verdicts).toBe(0);
  });
});

describe("unusable replies and private capture", () => {
  it.each([
    ["misnamed", /unexpected field/],
    ["prose", /not exactly one JSON value/],
    ["truncated", /stopped: max_tokens/],
    ["refusal", /stopped: refusal/],
  ] as const)("saves an unusable verdict for a %s reply, with its calls", async (step, problem) => {
    const network = anthropicNetwork({ message: [step] });
    const s = await setup(network);
    const runId = await withAnswers(s);
    const { stoppedBy } = await runEval({ ...plan, items: items.slice(0, 1) }, s.deps);
    expect(stoppedBy).toBeNull();
    const judgments = await store.judgments(runId, judgeId(s.deps.judge!));
    const record = judgments.get(items[0]!.id)![0]! as JudgmentRecord;
    expect(record).toMatchObject({ status: "error", attempts: 2, generationAttempts: 2 });
    expect(record.error).toMatch(problem);
    expect(record.verdict).toBeUndefined();
    expect(s.replies).toHaveLength(2);
  });

  it("keeps every reply, its run and input, without changing the calls", async () => {
    const network = anthropicNetwork({ message: ["prose", "ok"] });
    const s = await setup(network);
    const runId = await withAnswers(s);
    await runEval(plan, s.deps);
    expect(s.replies).toHaveLength(items.length + 1);
    expect(network.calls.message).toBe(items.length + 1);
    const [first, second] = s.replies;
    const answers = await store.answers(runId);
    const input = judgeInputFor(items[0]!, answers.get(items[0]!.id)!.outcome!, RUBRIC_V2_SCHEMA);
    expect(first).toMatchObject({ runId, item: items[0]!.id, inputHash: judgeInputHash(input) });
    expect(first!.reply).toMatchObject({ attempt: 1, parseProblem: expect.any(String) });
    expect(first!.reply.text.startsWith("Here.\n")).toBe(true);
    expect(first!.reply.outputSchemaSha256).toEqual(expect.any(String));
    expect(second!.reply).toMatchObject({ attempt: 2, parseProblem: null });
  });
});

describe("the old judge's verdicts", () => {
  it("are neither reused nor changed: the new judge grades every input itself", async () => {
    const s = await setup(anthropicNetwork());
    const runId = await withAnswers(s);
    const answers = await store.answers(runId);
    const old: Judge = {
      chat: s.deps.judge!.chat,
      rubric: RUBRIC_V2,
      parser: PROSE_PREFIX_PARSER,
    };
    const oldKey = judgeId(old);
    for (const item of items) {
      const input = judgeInputFor(item, answers.get(item.id)!.outcome!, RUBRIC_V2);
      await store.saveJudgment(runId, item.id, oldKey, {
        status: "done",
        inputHash: judgeInputHash(input),
        verdict: { rubric: "v2", key_points: [], sentences: [] },
      });
    }
    const before = await pool.query(
      "SELECT item_id, result, updated_at FROM eval_judgments WHERE judge_id = $1 ORDER BY item_id",
      [oldKey],
    );
    const key = judgeId(s.deps.judge!);
    expect(key).not.toBe(oldKey);
    // The same input hash under both, so only the judge's id keeps them apart.
    expect((await pendingWork(store, runId, items, key, "answer")).verdicts).toBe(items.length);
    const { calls } = await runEval(plan, s.deps);
    expect(calls.generation).toBe(items.length);
    const after = await pool.query(
      "SELECT item_id, result, updated_at FROM eval_judgments WHERE judge_id = $1 ORDER BY item_id",
      [oldKey],
    );
    expect(after.rows).toEqual(before.rows);
    expect((await store.judgments(runId, key)).size).toBe(items.length);
  });
});

describe("calibration under the round's binding", () => {
  const manyItems = factItems(20);
  const outcomes = new Map<string, AnswerOutcome>(
    manyItems.map((item, n) => [
      item.id,
      outcome(`- It says ${item.question.replace("?", "")} [S1].`, [
        source("S1", `u${n}`, `Passage ${n}.`),
        source("S2", `v${n}`, `Other ${n}.`),
      ]),
    ]),
  );
  const packetFor = (judge: Judge, runId: string) =>
    buildPacket({
      runId,
      judgeId: judgeId(judge),
      rubric: judge.rubric.version,
      context: "answer",
      items: manyItems,
      outcomes,
      at: new Date("2026-10-25T00:00:00Z"),
    });

  async function calibrate(ceiling: number, script = {}) {
    const network = anthropicNetwork(script);
    const judge = schemaJudge(network.fetchFn);
    const old: Judge = { chat: judge.chat, rubric: RUBRIC_V2, parser: PROSE_PREFIX_PARSER };
    const runId = `calibration-${++tag}`;
    const budgetName = `schema-calibration-${tag}`;
    await LedgerBudget.create(pool, budgetName, 5);
    await pool.query(
      `INSERT INTO eval_runs (id, identity) VALUES ($1, '{}') ON CONFLICT (id) DO NOTHING`,
      [runId],
    );
    const packet = packetFor(old, runId); // the packet stays the old judge's
    const binding = {
      judgeId: judgeId(judge),
      rubric: "v2-schema",
      parserPolicy: {
        id: SCHEMA_PROTOCOL.id,
        fingerprint: parserPolicyIdentity(SCHEMA_PROTOCOL),
      },
    };
    const gate = new DispatchGate({
      stopOnStatus: stopStatusesWithSchema("paid"),
      maxGenerationCalls: ceiling,
      maxTokenCountCalls: ceiling,
    });
    const captured: { task: LabelTask; reply: JudgeReply }[] = [];
    const run = (over: { judge?: Judge; binding?: typeof binding } = {}) =>
      judgeCalibration(packet, {
        pool,
        store,
        judge: over.judge ?? { ...judge, chat: gate.wrap(judge.chat) },
        budgetFor: () => stackBudgets([new SpendGuard(0.6), new LedgerBudget(pool, budgetName)]),
        priceOf: pricingFor,
        backoffMs: () => 0,
        refusalFor: (operation) => gate.refusalFor(operation),
        capture: async (task, reply) => {
          captured.push({ task, reply });
        },
        binding: over.binding ?? binding,
      });
    return { network, judge, old, packet, binding, gate, run, captured };
  }

  it("grades all 12 calibration tasks under the new judge, keeping every reply", async () => {
    const c = await calibrate(20);
    const result = await c.run();
    expect(result).toMatchObject({ judged: 12, errors: 0, stoppedBy: null });
    expect(c.gate.generationCalls).toBe(12);
    expect(c.gate.tokenCountCalls).toBe(12);
    expect(c.captured).toHaveLength(12);
    expect(await pendingCalibration(c.packet, store, c.binding.judgeId)).toEqual([]);
    expect(await pendingCalibration(c.packet, store, c.packet.judgeId)).toHaveLength(12);
    const task = c.packet.tasks.find((t) => t.calibration)!;
    const saved = await store.judgmentFor(
      c.packet.runId,
      `calibration:${task.itemId}`,
      c.binding.judgeId,
      task.inputHash,
    );
    expect(saved).toMatchObject({
      status: "done",
      parser: { policy: "verdict-schema-1", path: "schema" },
    });
    const body = c.network.seen.find((s) => s.kind === "count")!.body;
    expect(body.output_config).toMatchObject({ format: { type: "json_schema" } });
  });

  it("stops at its ceiling, with retries counted", async () => {
    const c = await calibrate(3, { message: ["misnamed", "misnamed", "ok"] });
    const result = await c.run();
    expect(c.gate.generationCalls).toBe(3);
    expect(result).toMatchObject({ errors: 1, judged: 1 });
    expect(result.stoppedBy).toMatch(/ceiling of 3 generation/);
  });

  it("stops on a provider's 400, and saves nothing for that task", async () => {
    const c = await calibrate(20, { message: [400] });
    const result = await c.run();
    expect(result).toMatchObject({ judged: 0, errors: 0 });
    expect(result.stoppedBy).toMatch(/400/);
    expect(c.network.calls.message).toBe(1);
    expect(await pendingCalibration(c.packet, store, c.binding.judgeId)).toHaveLength(12);
  });

  it("refuses the packet's own old judge once the round is bound to another", async () => {
    const c = await calibrate(20);
    await expect(c.run({ judge: c.old })).rejects.toThrow(/another judge or rubric \(v2-schema\)/);
    expect(c.network.calls).toEqual({ count: 0, message: 0 });
  });

  it("refuses a binding read under another policy, sending nothing", async () => {
    const c = await calibrate(20);
    await expect(
      c.run({
        binding: {
          ...c.binding,
          parserPolicy: {
            id: PROSE_PREFIX_PARSER.id,
            fingerprint: parserPolicyIdentity(PROSE_PREFIX_PARSER),
          },
        },
      }),
    ).rejects.toThrow(/read under prose-prefix-1, not this judge's verdict-schema-1/);
    expect(c.network.calls).toEqual({ count: 0, message: 0 });
  });
});

describe("summaries", () => {
  it("keeps baseline and calibration verdicts apart, naming no task", async () => {
    const s = await setup(anthropicNetwork());
    const runId = await withAnswers(s);
    await runEval(plan, s.deps);
    const key = judgeId(s.deps.judge!);
    await store.saveJudgment(runId, "calibration:someone", key, {
      status: "done",
      inputHash: "h",
      verdict: { rubric: "v2-schema", key_points: [], sentences: [] },
      generationAttempts: 2,
      tokenCountAttempts: 2,
      usage: [],
      costUsd: 0.5,
      countedUsd: 0.5,
    });
    const summary = await runCallSummary(store, runId, key);
    expect(summary.verdicts).toMatchObject({
      done: items.length,
      generationAttempts: items.length,
    });
    expect(summary.verdicts.listPriceUsd).toBeLessThan(0.5);
    expect(summary.calibrationVerdicts).toMatchObject({
      done: 1,
      errors: 0,
      generationAttempts: 2,
      listPriceUsd: 0.5,
      guardCountedUsd: 0.5,
    });
    expect(JSON.stringify(summary)).not.toContain("someone");
  });
});

describe("nothing here reaches the answer protocol", () => {
  it("leaves the answer schema and a fake answer model's requests as they were", () => {
    expect(Object.keys(ANSWER_UNITS_SCHEMA.properties as object)).toEqual(["kind", "units"]);
    const fake = createFakeChat(() => ({}));
    expect(fake.chat.structuredOutput).toBeUndefined();
  });
});
