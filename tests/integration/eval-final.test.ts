// The final test evaluation (M4-PLAN §3, Phase F), on the test database with fake models
// and committed synthetic evidence in a scratch git repository: bound to the verified selection
// and the full execution identity, one attempt per holdout unless a reason justifies another,
// simultaneous starts agree, and an interrupted attempt resumes with its own answers.
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { pricingFor } from "../../src/lib/cost/pricing";
import { QuotaTracker, withQuota, type QuotaGroup } from "../../src/lib/cost/quota";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { buildLock } from "../../src/lib/eval/dataset";
import { cachedEmbedder } from "../../src/lib/eval/embed-cache";
import { configFor } from "../../src/lib/eval/experiments";
import {
  authorizeFinal,
  completeFinalAttempt,
  finalAttempts,
  type FinalAttempt,
} from "../../src/lib/eval/final";
import { corpusIdentity, runIdentity, type RunIdentity } from "../../src/lib/eval/identity";
import { judgeId, RUBRIC_V1, type Judge } from "../../src/lib/eval/judge";
import { runEval } from "../../src/lib/eval/runner";
import {
  executionIdentity,
  SELECTION_FILE,
  selectFromEvidence,
  type ExecutionIdentity,
} from "../../src/lib/eval/selection";
import { EvalStore } from "../../src/lib/eval/store";
import { validatedJudge } from "../../src/lib/eval/validation";
import { ingestPages } from "../../src/lib/ingest/ingest";
import type { ChatModel } from "../../src/lib/llm/chat";
import { smokeResults, validationRound, writeEvidence } from "../helpers/eval-evidence";
import { factAnswerModel, factItems, oracleJudge } from "../helpers/eval-validation";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";
import { scratchRepo } from "../helpers/scratch-repo";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
let pool: pg.Pool;
const repo = scratchRepo();
const root = repo.root;

const dev = factItems(20);
const test = factItems(4, "test", 100); // the 12-item holdout
const lock = buildLock(
  [...dev, ...test],
  dev.slice(0, 30).map((i) => i.id),
  "seed",
  new Date("2026-10-20T00:00:00Z"),
  [],
);
const holdout = lock.testHash;
const judge: Judge = { chat: oracleJudge().chat, rubric: RUBRIC_V1 };
const embedder = createFakeEmbedder("fake-hash-v1").embedder;
const answer = factAnswerModel();
let clock = new Date("2026-10-20T18:00:00Z");
const quota = (perDay: number): QuotaGroup => ({
  name: "final-answers",
  tier: "free",
  limits: {
    perDay,
    perMinute: 1000,
    checkedOn: "2026-10-20",
    source: "test",
    tier: "free",
    project: "test",
  },
});
/** The answer model behind a daily quota, as the harness runs it. */
const chatWith = (perDay = 100) =>
  withQuota(answer.chat, new QuotaTracker(pool, quota(perDay), { now: () => clock }));

let corpus: Awaited<ReturnType<typeof corpusIdentity>>;
const identityFor = (chat: ChatModel, config = "baseline"): RunIdentity =>
  runIdentity({
    lock,
    fixtures: [],
    corpus,
    queryEmbedder: { model: embedder.model, dims: embedder.dims },
    config: configFor(config),
    answerModel: chat,
    repetition: 1,
  });

const authorize = async (over: { identity?: RunIdentity; reason?: string } = {}) =>
  authorizeFinal({
    pool,
    root,
    lock,
    validated: await validatedJudge(root),
    identity: over.identity ?? identityFor(chatWith()),
    judgeId: judgeId(judge),
    rerunReason: over.reason,
  });
const refusal = (promise: Promise<unknown>) =>
  promise.then(
    () => "allowed",
    (e: Error) => e.message,
  );

const finalRun = (final: NonNullable<RunIdentity["final"]>, chat: ChatModel, config = "baseline") =>
  runEval(
    { items: test, fixtures: [], lock, config: configFor(config), repetitions: [1], final },
    {
      pool,
      store: new EvalStore(pool),
      embedder: cachedEmbedder(pool, embedder),
      embedPricing: FREE,
      chat,
      judge,
      priceOf: pricingFor,
      budgetFor: () => new SpendGuard(1),
      retryBackoffMs: () => 0,
    },
  );

/** Writes the selection over the committed evidence and commits it. */
async function commitSelection() {
  const record = await selectFromEvidence({ root, lock, validated: await validatedJudge(root) });
  await writeFile(path.join(root, SELECTION_FILE), JSON.stringify(record, null, 2) + "\n");
  repo.commit(`select ${record.chosen}`);
  return record;
}

let base: ExecutionIdentity;
const smoke = (config: string, correctness: number[]) =>
  smokeResults({ config, base, lock, judge, correctness });

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 8 });
  const client = await pool.connect();
  try {
    const { rows } = await client.query<{ db: string }>("SELECT current_database() AS db");
    if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
    await client.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
    await runMigrations(client, path.resolve("db/migrations"));
    // The baseline's corpus name, so the selected identity is the one these runs compute.
    const report = await ingestPages({
      client,
      corpus: "main",
      baseUrl: FIXTURE_BASE_URL,
      pages: FIXTURE_PAGES.map(fixturePage),
      embedder,
      pricing: FREE,
      guard: new SpendGuard(1),
    });
    if (report.stopped) throw new Error(report.stopped);
    corpus = await corpusIdentity(client, "main");
  } finally {
    client.release();
  }
  base = executionIdentity(identityFor(chatWith()));
  // Validated judge, dev evidence where no arm beats the baseline, and the committed selection.
  await validationRound(repo, judge);
  for (const [config, c] of [
    ["baseline", [0.7, 0.72, 0.71]],
    ["k-4", [0.7]],
    ["k-12", [0.69]],
    ["vector-only", [0.7]],
    ["chunk-400", [0.7]],
  ] as const) {
    await writeEvidence(root, `${config}-smoke`, smoke(config, [...c]));
  }
  repo.commit("smoke results");
  expect((await commitSelection()).chosen).toBe("baseline");
}, 120_000);

afterAll(async () => {
  await pool?.end();
  repo.remove();
});

describe("the final evaluation", { timeout: 120_000 }, () => {
  let first: FinalAttempt["runId"];

  it("refuses a changed answer model or prompt, with or without a reason", async () => {
    const otherModel = { ...chatWith(), settings: { ...answer.chat.settings, temperature: 1 } };
    expect(await refusal(authorize({ identity: identityFor(otherModel) }))).toMatch(
      /differs from the selected one in: answerModel/,
    );
    const otherPrompt = { ...identityFor(chatWith()), prompt: "a revised prompt" };
    expect(await refusal(authorize({ identity: otherPrompt, reason: "new prompt" }))).toMatch(
      /differs from the selected one in: prompt/,
    );
    expect(await refusal(authorize({ identity: identityFor(chatWith(), "k-4") }))).toMatch(
      /chose "baseline", not "k-4"/,
    );
    expect(await finalAttempts(pool, holdout)).toEqual([]);
  });

  it("agrees on one attempt when two processes start at once", async () => {
    const [a, b] = await Promise.all([authorize(), authorize()]);
    expect([a.action, b.action].sort()).toEqual(["resume", "start"]);
    expect(a).toMatchObject({ attempt: 1, runId: b.runId, final: { holdout, attempt: 1 } });
    expect(await finalAttempts(pool, holdout)).toHaveLength(1);
    first = a.runId;
  });

  it("resumes an interrupted attempt with its own answers, generating only what's missing", async () => {
    const generates = answer.stats.generates;
    const start = await authorize();
    expect(start).toMatchObject({ action: "resume", attempt: 1, runId: first });
    const day1 = await finalRun(start.final, chatWith(5));
    expect(day1.stoppedBy).toMatch(/QuotaExhaustedError/);
    expect(day1.runs[0]).toMatchObject({ runId: first, answered: 5 });

    clock = new Date("2026-10-21T18:00:00Z"); // the quota's next day
    const resumed = await authorize();
    expect(resumed).toMatchObject({ action: "resume", attempt: 1, runId: first });
    const day2 = await finalRun(resumed.final, chatWith(5 + 7));
    expect(day2.stoppedBy).toBeNull();
    expect(day2.runs[0]).toMatchObject({ runId: first, answered: 7 });
    expect(answer.stats.generates - generates).toBe(test.length);
    await completeFinalAttempt(pool, holdout, 1, "eval/results/final-baseline-attempt-1.json");
  });

  it("refuses a second attempt without a reason", async () => {
    expect(await refusal(authorize())).toMatch(/already ran \(attempt 1, complete\)/);
  });

  it("doesn't let a reason bypass a stale selection", async () => {
    const record = JSON.parse(await readFile(path.join(root, SELECTION_FILE), "utf8")) as {
      sources: { file: string }[];
    };
    const source = path.join(root, record.sources[2]!.file);
    const original = await readFile(source, "utf8");
    await writeFile(source, original.replace('"correctness": 0.69', '"correctness": 0.68'));
    repo.commit("an edited k-12 result");
    expect(await refusal(authorize({ reason: "rerun after a judge fix" }))).toMatch(
      /k-12-smoke\.json changed since the selection/,
    );
    await writeFile(source, original);
    repo.commit("restored");
  });

  it("runs a justified rerun as a new attempt with fresh answers, keeping the first", async () => {
    const generates = answer.stats.generates;
    const rerun = await authorize({ reason: "the free tier timed out on half the items" });
    expect(rerun).toMatchObject({ action: "rerun", attempt: 2 });
    expect(rerun.runId).not.toBe(first);
    const result = await finalRun(rerun.final, chatWith(100));
    expect(result.runs[0]).toMatchObject({ runId: rerun.runId, answered: test.length });
    expect(answer.stats.generates - generates).toBe(test.length);
    await completeFinalAttempt(pool, holdout, 2, "eval/results/final-baseline-attempt-2.json");
    expect(
      (await finalAttempts(pool, holdout)).map(({ attempt, reason, status }) => ({
        attempt,
        reason,
        status,
      })),
    ).toEqual([
      { attempt: 1, reason: null, status: "complete" },
      { attempt: 2, reason: "the free tier timed out on half the items", status: "complete" },
    ]);
  });

  it("doesn't grant another attempt for a different run id, even under a new valid selection", async () => {
    // New dev evidence makes k-4 the choice: a different config, so a different run id.
    await writeEvidence(root, "k-4-smoke", smoke("k-4", [0.8]));
    repo.commit("k-4 again");
    expect((await commitSelection()).chosen).toBe("k-4");
    expect(await refusal(authorize({ identity: identityFor(chatWith(), "k-4") }))).toMatch(
      /already ran \(attempt 2, complete\)/,
    );
    expect(await finalAttempts(pool, holdout)).toHaveLength(2);
  });
});
