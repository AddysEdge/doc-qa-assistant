// Calibration judging under an invocation's dispatch gate (eval:label judge
// --max-generation-calls N), with fake providers on the test database: the ceiling's boundary,
// provider and malformed-verdict retries counted against it, refusal before any reservation,
// cancellation, the paid 402 stop, resuming, and the no-call preview.
import { mkdtemp, readdir, readFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";
import type { AnswerOutcome } from "../../src/lib/answer/answer";
import { DispatchGate } from "../../src/lib/cost/dispatch-gate";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard, stackBudgets } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import type { EvalItem, ItemType } from "../../src/lib/eval/dataset";
import {
  judgeId,
  RUBRIC_V1,
  RUBRIC_V2,
  type Judge,
  type JudgeReply,
} from "../../src/lib/eval/judge";
import {
  appendHistory,
  saveCapture,
  type CapturedReply,
} from "../../src/lib/eval/judge-diagnostic";
import { buildPacket, type LabelPacket, type LabelTask } from "../../src/lib/eval/labels";
import { judgeKey, WorkLeases } from "../../src/lib/eval/leases";
import { EvalStore } from "../../src/lib/eval/store";
import {
  judgeCalibration,
  judgeCeilingProblem,
  pendingCalibration,
} from "../../src/lib/eval/validation";
import type { ChatRequest, ChatResult } from "../../src/lib/llm/chat";
import { ProviderError } from "../../src/lib/llm/errors";
import { makeItem } from "../helpers/eval-items";
import { outcome, source } from "../helpers/eval-outcomes";
import { createFakeChat } from "../helpers/fake-chat";

let pool: pg.Pool;
let store: EvalStore;

const items: EvalItem[] = (["single_fact", "synthesis", "procedural"] as ItemType[]).flatMap(
  (type, t) =>
    Array.from({ length: 20 }, (_, i) =>
      makeItem({ id: `${type}-${i}`, type, expected_key_points: [`point ${t}-${i}`] }),
    ),
);
const outcomes = new Map<string, AnswerOutcome>(
  items.map((item, n) => [
    item.id,
    outcome(`- Step ${n} [S1].\n\n\`\`\`\nSELECT ${n};\n\`\`\``, [
      source("S1", `u${n}`, `Passage ${n}.`),
      source("S2", `v${n}`, `Other ${n}.`),
    ]),
  ]),
);

/** A valid verdict for the message's decisions, under the rubric its system prompt names. */
function verdict(request: ChatRequest): string {
  const rubric = /"rubric":"(v\d+)"/.exec(request.system)![1]!;
  const count = (tag: string) =>
    (request.userMessage.match(new RegExp(`<${tag} index=`, "g")) ?? []).length;
  return JSON.stringify({
    rubric,
    key_points: Array.from({ length: count("key_point") }, (_, index) => ({
      index,
      present: true,
    })),
    sentences: Array.from({ length: count("sentence") }, (_, index) => ({
      index,
      supported: true,
    })),
  });
}

type Step =
  "ok" | "malformed" | "wrong-count" | ProviderError | ((controller: AbortController) => never);
/** A judge that plays `steps` call by call (the last repeats), then answers correctly. */
function scriptedJudge(steps: Step[] = ["ok"], controller = new AbortController()) {
  return createFakeChat((request: ChatRequest, call: number): Partial<ChatResult> => {
    const step = steps[Math.min(call, steps.length) - 1]!;
    if (step instanceof ProviderError) throw step;
    if (typeof step === "function") step(controller);
    if (step === "wrong-count") {
      // A well-formed verdict with one sentence entry too few.
      const v = JSON.parse(verdict(request)) as { sentences: unknown[] };
      return { text: JSON.stringify({ ...v, sentences: v.sentences.slice(1) }) };
    }
    return { text: step === "malformed" ? "not json" : verdict(request) };
  });
}

let tag = 0;
async function setup(steps: Step[] = ["ok"], ceiling?: number, controller = new AbortController()) {
  const runId = `calibration-run-${++tag}`;
  const budget = `calibration-${tag}`;
  await LedgerBudget.create(pool, budget, 5);
  const fake = scriptedJudge(steps, controller);
  const judge: Judge = { chat: fake.chat, rubric: RUBRIC_V2 };
  const packet: LabelPacket = buildPacket({
    runId,
    judgeId: judgeId(judge),
    rubric: "v2",
    context: "answer",
    items,
    outcomes,
    at: new Date("2026-10-25T00:00:00Z"),
  });
  const gate = new DispatchGate({
    stopOnStatus: [402, 429],
    ...(ceiling !== undefined && { maxGenerationCalls: ceiling, maxTokenCountCalls: ceiling }),
  });
  const run = (
    over: {
      gate?: DispatchGate;
      signal?: AbortSignal;
      capture?: (task: LabelTask, reply: JudgeReply) => Promise<void>;
    } = {},
  ) => {
    const g = over.gate ?? gate;
    return judgeCalibration(packet, {
      pool,
      store,
      judge: { ...judge, chat: g.wrap(fake.chat) },
      budgetFor: () => stackBudgets([new SpendGuard(0.6), new LedgerBudget(pool, budget)]),
      priceOf: pricingFor,
      backoffMs: () => 0,
      refusalFor: (operation) => g.refusalFor(operation),
      ...(over.signal && { signal: over.signal }),
      ...(over.capture && { capture: over.capture }),
    });
  };
  const ledger = () => LedgerBudget.status(pool, budget);
  const pending = () => pendingCalibration(packet, store, judgeId(judge));
  return { packet, judge, fake, gate, run, ledger, pending, runId };
}

const status = (code: number) =>
  new ProviderError(`Anthropic returned ${code}`, code, code === 429 || code >= 500);

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 6 });
  const { rows } = await pool.query<{ db: string }>("SELECT current_database() AS db");
  if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
  await pool.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
  const client = await pool.connect();
  try {
    await runMigrations(client, path.resolve("db/migrations"));
  } finally {
    client.release();
  }
  store = new EvalStore(pool);
});

beforeEach(async () => {
  await pool.query("TRUNCATE eval_judgments");
});

afterAll(async () => {
  await pool?.end();
});

describe("calibration judging under a ceiling", () => {
  it("previews pending work with no call and no reservation", async () => {
    const { pending, fake, ledger, packet } = await setup();
    const calibration = packet.tasks.filter((t) => t.calibration);
    expect((await pending()).map((t) => t.id)).toEqual(calibration.map((t) => t.id));
    expect(calibration).toHaveLength(12);
    expect(fake.stats.counts + fake.stats.generates).toBe(0);
    expect(await ledger()).toMatchObject({ spentUsd: 0, reservedUsd: 0, settledCalls: 0 });
  });

  it("judges exactly N tasks under a ceiling of N, then claims and reserves nothing more", async () => {
    const { run, gate, fake, ledger, pending, packet, judge, runId } = await setup(["ok"], 5);
    const result = await run();
    expect(result).toMatchObject({ judged: 5, errors: 0, busy: 0 });
    expect(result.stoppedBy).toMatch(/ceiling of 5 generation call/);
    expect(gate.generationCalls).toBe(5);
    expect(gate.tokenCountCalls).toBe(5);
    expect(fake.stats.generates).toBe(5);
    expect(await pending()).toHaveLength(7);
    const status = await ledger();
    expect(status).toMatchObject({ reservedUsd: 0, openReservations: 0, settledCalls: 10 });
    // The next task was never claimed: its lease is free for the next invocation.
    const next = (await pending())[0]!;
    const leases = await WorkLeases.open(pool);
    try {
      expect(
        await leases.claim(judgeKey(runId, `calibration:${next.itemId}`, judgeId(judge))),
      ).toBe(true);
    } finally {
      await leases.close();
    }
    expect(packet.tasks.filter((t) => t.calibration)).toHaveLength(12);
  });

  it("counts provider and malformed-verdict retries against the ceiling", async () => {
    // The first verdict: a 503 (retried by the guard), then a malformed reply (retried by the
    // judge), then a good one: 3 generation calls and 2 token counts. Then one call each.
    const { run, gate, pending } = await setup([status(503), "malformed", "ok"], 32);
    const result = await run();
    expect(result).toMatchObject({ judged: 12, errors: 0, stoppedBy: null });
    expect(gate.generationCalls).toBe(3 + 11);
    expect(gate.tokenCountCalls).toBe(2 + 11);
    expect(await pending()).toHaveLength(0);
  });

  it("refuses a malformed verdict's retry at the ceiling, before reserving it, and saves nothing", async () => {
    const { run, gate, fake, ledger, pending } = await setup(["malformed"], 1);
    const result = await run();
    expect(result).toMatchObject({ judged: 0, errors: 0 });
    expect(result.stoppedBy).toMatch(/DispatchRefusedError: Not sent: the ceiling of 1 generation/);
    expect(gate.generationCalls).toBe(1);
    expect(fake.stats.generates).toBe(1);
    expect(fake.stats.counts).toBe(1); // the retry's count was refused too
    expect(await pending()).toHaveLength(12);
    expect(await ledger()).toMatchObject({ reservedUsd: 0, openReservations: 0, settledCalls: 2 });
  });

  it("ends on the first paid 402, without a retry, keeping the verdicts already saved", async () => {
    const { run, gate, fake, pending } = await setup(["ok", status(402)], 32);
    const result = await run();
    expect(result.judged).toBe(1);
    expect(result.stoppedBy).toMatch(/ProviderStopError: .*402.*ends this run/);
    expect(gate.stoppedBy).toMatch(/402, which ends this run/);
    expect(fake.stats.generates).toBe(2);
    expect(await pending()).toHaveLength(11);
  });

  it("starts nothing once cancelled", async () => {
    const { run, fake, ledger } = await setup(["ok"], 32);
    const controller = new AbortController();
    controller.abort();
    expect(await run({ signal: controller.signal })).toMatchObject({
      judged: 0,
      stoppedBy: "cancelled",
    });
    expect(fake.stats.counts + fake.stats.generates).toBe(0);
    expect(await ledger()).toMatchObject({ spentUsd: 0, reservedUsd: 0 });
  });

  it("stops when cancelled mid-verdict, keeps saved verdicts and frees the interrupted task", async () => {
    const controller = new AbortController();
    const cancelling = (c: AbortController): never => {
      c.abort(new Error("cancelled"));
      throw new DOMException("aborted", "AbortError");
    };
    const { run, pending, ledger, runId, judge } = await setup(
      ["ok", "ok", cancelling],
      32,
      controller,
    );
    const result = await run({ signal: controller.signal });
    expect(result).toMatchObject({ judged: 2, stoppedBy: "cancelled" });
    const left = await pending();
    expect(left).toHaveLength(10);
    expect(await ledger()).toMatchObject({ reservedUsd: 0, openReservations: 0 });
    const leases = await WorkLeases.open(pool);
    try {
      expect(
        await leases.claim(judgeKey(runId, `calibration:${left[0]!.itemId}`, judgeId(judge))),
      ).toBe(true);
    } finally {
      await leases.close();
    }
  });

  it("resumes: a later invocation judges only what's pending and leaves saved verdicts alone", async () => {
    const { run, pending, packet, runId, judge } = await setup(["ok"], 5);
    await run();
    const saved = await pool.query<{ item_id: string; updated_at: Date }>(
      "SELECT item_id, updated_at FROM eval_judgments WHERE run_id = $1 ORDER BY item_id",
      [runId],
    );
    expect(saved.rows).toHaveLength(5);
    const second = new DispatchGate({ maxGenerationCalls: 32, maxTokenCountCalls: 32 });
    expect(await run({ gate: second })).toMatchObject({ judged: 7, stoppedBy: null });
    expect(second.generationCalls).toBe(7);
    expect(await pending()).toHaveLength(0);
    const after = await pool.query<{ item_id: string; updated_at: Date }>(
      "SELECT item_id, updated_at FROM eval_judgments WHERE run_id = $1 AND item_id = ANY($2) ORDER BY item_id",
      [runId, saved.rows.map((r) => r.item_id)],
    );
    expect(after.rows).toEqual(saved.rows);
    expect(judgeId(judge)).toBe(packet.judgeId);
  });

  it("refuses another judge or rubric before any call", async () => {
    const { packet, fake } = await setup();
    const v1: Judge = { chat: fake.chat, rubric: RUBRIC_V1 };
    await expect(
      judgeCalibration(packet, {
        pool,
        store,
        judge: v1,
        budgetFor: () => new SpendGuard(0.6),
        priceOf: pricingFor,
      }),
    ).rejects.toThrow(/another judge or rubric/);
    expect(fake.stats.counts + fake.stats.generates).toBe(0);
  });
});

describe("judgeCeilingProblem", () => {
  it("makes a paid judge name its ceiling, and accepts only whole numbers from 1", () => {
    expect(judgeCeilingProblem("paid", undefined)).toMatch(/add --max-generation-calls N/);
    expect(judgeCeilingProblem("paid", 0)).toMatch(/whole number, 1 or more/);
    expect(judgeCeilingProblem("paid", 2.5)).toMatch(/whole number, 1 or more/);
    expect(judgeCeilingProblem("paid", Number.NaN)).toMatch(/whole number, 1 or more/);
    expect(judgeCeilingProblem("paid", 32)).toBeNull();
    expect(judgeCeilingProblem("free", undefined)).toBeNull();
  });
});

describe("private capture during calibration", () => {
  it("keeps every reply, unusable and wrong-count ones included, and changes no call or outcome", async () => {
    const steps: Step[] = ["malformed", "wrong-count", "ok"];
    const plain = await setup(steps, 32);
    const withCapture = await setup(steps, 32);
    const replies: { task: string; reply: JudgeReply }[] = [];
    const a = await plain.run();
    const b = await withCapture.run({
      capture: async (task, reply) => {
        replies.push({ task: task.id, reply });
      },
    });
    expect(b).toEqual(a);
    expect([withCapture.gate.generationCalls, withCapture.gate.tokenCountCalls]).toEqual([
      plain.gate.generationCalls,
      plain.gate.tokenCountCalls,
    ]);
    // The first task's two replies failed, the second for its entry count; both were kept.
    expect(a).toMatchObject({ judged: 11, errors: 1, stoppedBy: null });
    expect(replies).toHaveLength(withCapture.fake.stats.generates);
    expect(replies[0]!.reply).toMatchObject({
      attempt: 1,
      text: "not json",
      parseProblem: "not JSON",
    });
    expect(replies[1]!.reply.attempt).toBe(2);
    expect(replies[1]!.reply.parseProblem).toMatch(/^sentences must have \d+ entries/);
    expect(replies[1]!.task).toBe(replies[0]!.task);
    expect(replies.slice(2).every((r) => r.reply.parseProblem === null)).toBe(true);
    expect(judgeId(withCapture.judge)).toBe(withCapture.packet.judgeId);
  });

  it("names captures safely on Windows and never overwrites one", async () => {
    const dir = await mkdtemp(path.join(os.tmpdir(), "calibration-capture-"));
    const reply = {
      attempt: 1,
      text: "x",
      stopReason: "end_turn",
      servedBy: "m",
      usage: [],
      countedInputTokens: 1,
      countMs: 1,
      generationMs: 1,
      costUsd: 0,
      reservationUsd: 0,
      parseProblem: null,
      capturedAt: "t",
      runId: "r",
      itemId: "calibration:d024",
      taskId: "t07",
      judgeId: "j",
      inputHash: "h",
      parserPolicy: { id: "prose-prefix-1", fingerprint: "f" },
    } satisfies CapturedReply;
    const file = await saveCapture(dir, reply);
    expect(path.basename(file)).toBe("calibration_d024-attempt-1.json");
    expect(path.basename(file)).not.toMatch(/[<>:"/\\|?*]/);
    expect(JSON.parse(await readFile(file, "utf8"))).toEqual(reply);
    await expect(saveCapture(dir, reply)).rejects.toThrow(/EEXIST/);
  });

  it("only ever appends to the private history", async () => {
    const dir = await mkdtemp(path.join(os.tmpdir(), "calibration-history-"));
    await appendHistory(dir, [{ n: 1 }, { n: 2 }]);
    const file = await appendHistory(dir, [{ n: 3 }]);
    const lines = (await readFile(file, "utf8"))
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l));
    expect(lines).toEqual([{ n: 1 }, { n: 2 }, { n: 3 }]);
    expect(await readdir(dir)).toEqual(["history.jsonl"]);
  });
});
