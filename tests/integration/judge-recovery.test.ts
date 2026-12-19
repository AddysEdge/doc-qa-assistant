// Offline verdict recovery with fake providers on the test database: captures made through the
// real diagnostic path, checked against everything recorded about them, read under the frozen
// policy, saved with their provenance and the error record they replace, and nothing charged.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard, stackBudgets } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import {
  judgeId,
  judgeInputHash,
  parseVerdict,
  parserPolicyIdentity,
  PROSE_PREFIX_PARSER,
  RUBRIC_V2,
  type Judge,
  type JudgeInput,
} from "../../src/lib/eval/judge";
import {
  JUDGE_DIAGNOSTIC_SCHEMA,
  runJudgeDiagnostic,
  type CapturedReply,
} from "../../src/lib/eval/judge-diagnostic";
import {
  checkCapture,
  recordSha256,
  recoveredRecord,
  type DiagnosticReport,
} from "../../src/lib/eval/judge-recovery";
import { EvalStore, type JudgmentRecord } from "../../src/lib/eval/store";
import { createFakeChat } from "../helpers/fake-chat";

let pool: pg.Pool;
let store: EvalStore;

const input: JudgeInput = {
  question: "How?",
  keyPoints: ["K1"],
  answer: "- T [S1].\n\n```\nSELECT 1;\n```",
  sentences: [{ text: "T [S1].", passages: [{ id: "S1", content: "P" }] }],
};
const inputHash = judgeInputHash(input);
const V = JSON.stringify({
  rubric: "v2",
  key_points: [{ index: 0, present: true }],
  sentences: [{ index: 0, supported: false }],
});
const RUN = "run-r";

/** A diagnostic of one item through the real path, its capture and report, and a stored error. */
async function diagnosed(reply: string, tag: string, over: Partial<CapturedReply> = {}) {
  const budget = `recover-${tag}`;
  await LedgerBudget.create(pool, budget, 5);
  const judge: Judge = { chat: createFakeChat(() => ({ text: reply })).chat, rubric: RUBRIC_V2 };
  const captures: CapturedReply[] = [];
  const result = await runJudgeDiagnostic([{ itemId: tag, input, inputHash }], {
    judge,
    runId: RUN,
    budgetFor: () => stackBudgets([new SpendGuard(0.6), new LedgerBudget(pool, budget)]),
    priceOf: pricingFor,
    limits: { maxGenerationCalls: 1, maxTokenCountCalls: 1 },
    save: async (r) => {
      captures.push(r);
    },
  });
  const report: DiagnosticReport = {
    schema: JUDGE_DIAGNOSTIC_SCHEMA,
    run: RUN,
    judge: { id: judgeId(judge) },
    privateCaptures: "notes/judge-diagnostics/x/ (gitignored)",
    items: result.items,
  };
  const error: JudgmentRecord = {
    status: "error",
    inputHash,
    error: "JudgeError: The judge's verdict was unusable twice: not JSON",
    attempts: 2,
    provider: "anthropic",
    providerTier: "paid",
  };
  await store.saveJudgment(RUN, tag, judgeId(judge), error);
  return { judge, capture: { ...captures[0]!, ...over }, report, error, budget };
}

const check = (
  d: Awaited<ReturnType<typeof diagnosed>>,
  over: Partial<Parameters<typeof checkCapture>[0]> = {},
) =>
  checkCapture({
    capture: d.capture,
    report: d.report,
    runId: RUN,
    itemId: d.capture.itemId,
    judgeKey: judgeId(d.judge),
    judgeModel: d.judge.chat.model,
    storedInputHash: inputHash,
    input,
    inputHash,
    rubric: RUBRIC_V2,
    policy: PROSE_PREFIX_PARSER,
    ...over,
  });

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 4 });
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

afterAll(async () => {
  await pool?.end();
});

describe("verdict recovery", () => {
  it("recovers a verified prose-prefixed capture, keeps the error record, and charges nothing", async () => {
    const d = await diagnosed(`Some notes first.\n${V}`, "ok");
    const result = check(d);
    expect(result).toMatchObject({ ok: true, path: "prose-prefix" });
    if (!result.ok) throw new Error("unreachable");
    const spentBefore = await LedgerBudget.status(pool, d.budget);
    const record = recoveredRecord({
      capture: d.capture,
      captureFile: "notes/judge-diagnostics/x/ok-attempt-1.json",
      captureSha256: "c",
      reportFile: "results/diagnostics/x.json",
      reportSha256: "r",
      verdict: result.verdict,
      path: result.path,
      policy: PROSE_PREFIX_PARSER,
      reported: result.reported,
      supersedes: d.error,
      at: new Date("2026-10-25T00:00:00Z"),
    });
    await store.saveJudgment(RUN, "ok", judgeId(d.judge), record);
    const stored = await store.judgmentFor(RUN, "ok", judgeId(d.judge), inputHash);
    expect(stored).toMatchObject({
      status: "done",
      verdict: parseVerdict(V, input, RUBRIC_V2),
      parser: {
        policy: "prose-prefix-1",
        fingerprint: parserPolicyIdentity(PROSE_PREFIX_PARSER),
        path: "prose-prefix",
      },
      attempts: 1,
      generationAttempts: 1,
      tokenCountAttempts: 1,
      usage: d.capture.usage,
      costUsd: d.capture.costUsd,
      provider: "anthropic",
      providerTier: "paid",
      recovery: {
        from: "judge-reply-diagnostic",
        report: { file: "results/diagnostics/x.json", sha256: "r" },
        capture: { sha256: "c", capturedAt: d.capture.capturedAt },
      },
      supersedes: d.error,
    });
    expect(stored!.timings).toEqual({
      countMs: d.capture.countMs,
      generationMs: d.capture.generationMs,
    }); // no total: it wasn't measured
    expect(recordSha256(stored!.supersedes)).toBe(recordSha256(d.error));
    expect(await LedgerBudget.status(pool, d.budget)).toEqual(spentBefore);
  });

  it("never replaces a finished verdict", async () => {
    const d = await diagnosed(`Notes.\n${V}`, "done-already");
    const done: JudgmentRecord = {
      status: "done",
      inputHash,
      verdict: parseVerdict(V, input, RUBRIC_V2) as never,
    };
    await pool.query("DELETE FROM eval_judgments WHERE item_id = 'done-already'");
    await store.saveJudgment(RUN, "done-already", judgeId(d.judge), done);
    const result = check(d);
    if (!result.ok) throw new Error("unreachable");
    await store.saveJudgment(
      RUN,
      "done-already",
      judgeId(d.judge),
      recoveredRecord({
        capture: d.capture,
        captureFile: "f",
        captureSha256: "c",
        reportFile: "r",
        reportSha256: "r",
        verdict: result.verdict,
        path: result.path,
        policy: PROSE_PREFIX_PARSER,
        reported: result.reported,
        supersedes: done,
        at: new Date(),
      }),
    );
    expect(await store.judgmentFor(RUN, "done-already", judgeId(d.judge), inputHash)).toEqual(done);
  });

  it.each([
    ["altered text", { text: `Different notes.\n${V}` }, /structure the report recorded/],
    ["altered usage", { usage: [] }, /metadata differs/],
    ["another served model", { servedBy: "claude-haiku-5-5" }, /served by claude-haiku-5-5/],
    ["an abnormal finish", { stopReason: "max_tokens" }, /stopped: max_tokens/],
    ["another input", { inputHash: "x" }, /not the stored grading input/],
    ["another run", { runId: "other" }, /another run/],
  ])("refuses a capture with %s", async (_, over, problem) => {
    const d = await diagnosed(
      `Notes.\n${V}`,
      `bad-${Object.keys(over)[0]}`,
      over as Partial<CapturedReply>,
    );
    const result = check(d);
    expect(result.ok).toBe(false);
    expect(JSON.stringify(result)).toMatch(problem);
  });

  it("refuses a capture the frozen policy can't read", async () => {
    const d = await diagnosed(`Notes.\n${V}\nAnd a closing remark.`, "trailing");
    const result = check(d);
    expect(result).toMatchObject({
      ok: false,
      problems: ["not readable under prose-prefix-1: not JSON"],
    });
  });
});
