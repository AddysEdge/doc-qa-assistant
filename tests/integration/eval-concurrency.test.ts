// Fix 1: workers resuming the same run concurrently must not duplicate work, and every stored
// judgment must be of the stored answer, bound to the exact grading input.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { citedSentences } from "../../src/lib/citations/validate";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { buildLock, type EvalItem } from "../../src/lib/eval/dataset";
import { cachedEmbedder } from "../../src/lib/eval/embed-cache";
import { CONFIGS } from "../../src/lib/eval/experiments";
import { judgeId, judgeInputFor, RUBRIC_V1 } from "../../src/lib/eval/judge";
import { runEval, scoreRun, type EvalDeps } from "../../src/lib/eval/runner";
import { EvalStore } from "../../src/lib/eval/store";
import { ingestPages } from "../../src/lib/ingest/ingest";
import { makeItem } from "../helpers/eval-items";
import { createFakeChat } from "../helpers/fake-chat";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
let pool: pg.Pool;
const items: EvalItem[] = [
  makeItem({ id: "a1", split: "dev" }),
  makeItem({
    id: "a2",
    split: "dev",
    question: "Which CREATE INDEX option avoids locking out writes?",
  }),
  makeItem({
    id: "a3",
    split: "dev",
    question: "Can a B-tree index be built while inserts keep running?",
  }),
];
const lock = buildLock(items, ["a1"], "seed", new Date("2026-10-20T00:00:00Z"), []);
const config = { ...CONFIGS.baseline!, corpus: "test" };
const plan = (repetitions = [1]) => ({ items, fixtures: [], lock, config, repetitions });
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/**
 * A worker with its own fake answer model and judge. Answers differ by worker (A: one sentence;
 * B: two), and the judge reports one sentence verdict per sentence it was shown.
 */
function worker(name: "A" | "B", timing: { answerMs: number; judgeMs: number }) {
  const answer = createFakeChat(async () => {
    await sleep(timing.answerMs);
    return {
      text:
        name === "A" ? "Use CONCURRENTLY [S1]." : "Use CONCURRENTLY [S1]. Writes continue [S1].",
    };
  });
  const judge = createFakeChat(async (request) => {
    await sleep(timing.judgeMs);
    const count = (tag: string) =>
      (request.userMessage.match(new RegExp(`<${tag} index=`, "g")) ?? []).length;
    return {
      text: JSON.stringify({
        rubric: "v1",
        key_points: Array.from({ length: count("key_point") }, (_, index) => ({
          index,
          present: true,
        })),
        sentences: Array.from({ length: count("sentence") }, (_, index) => ({
          index,
          supported: true,
        })),
      }),
    };
  });
  const deps: EvalDeps = {
    pool,
    store: new EvalStore(pool),
    embedder: cachedEmbedder(pool, createFakeEmbedder("fake-hash-v1").embedder),
    embedPricing: FREE,
    chat: answer.chat,
    judge: { chat: judge.chat, rubric: RUBRIC_V1 },
    priceOf: pricingFor,
    budgetFor: () => new SpendGuard(1),
    retryBackoffMs: () => 0,
  };
  return { deps, answer, judge };
}

/** Every stored judgment must judge the stored answer: same number of sentences. */
async function storedPairs(runId: string, judgeKey: string) {
  const store = new EvalStore(pool);
  const answers = await store.answers(runId);
  const { rows } = await pool.query<{
    item_id: string;
    result: { verdict: { sentences: unknown[] } };
  }>(
    "SELECT item_id, result FROM eval_judgments WHERE run_id = $1 AND judge_id = $2 AND status = 'done'",
    [runId, judgeKey],
  );
  return rows.map((r) => ({
    item: r.item_id,
    answerSentences: citedSentences(answers.get(r.item_id)!.outcome!.text).length,
    judgedSentences: r.result.verdict.sentences.length,
  }));
}

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 12 });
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
  await pool.query("TRUNCATE eval_runs, eval_answers, eval_judgments, query_embeddings");
});

afterAll(async () => {
  await pool?.end();
});

describe("two workers resuming the same run", () => {
  it("dispatch each answer once, and judge the answer that was stored", async () => {
    // A answers first but judges slowly; B answers later and judges fast. Without coordination,
    // B's judgment of its own unsaved answer lands first and sticks to A's stored answer.
    const a = worker("A", { answerMs: 10, judgeMs: 300 });
    const b = worker("B", { answerMs: 60, judgeMs: 5 });
    const [ra, rb] = await Promise.all([runEval(plan(), a.deps), runEval(plan(), b.deps)]);
    expect(ra.runs[0]!.runId).toBe(rb.runs[0]!.runId);
    const runId = ra.runs[0]!.runId;
    const pairs = await storedPairs(runId, judgeId(a.deps.judge!));
    expect(pairs).toHaveLength(items.length);
    for (const p of pairs) expect(p).toEqual({ ...p, judgedSentences: p.answerSentences });

    expect(a.answer.stats.generates + b.answer.stats.generates).toBe(items.length);
    expect(a.judge.stats.generates + b.judge.stats.generates).toBe(items.length);
    const { aggregates } = await scoreRun(a.deps.store, runId, items, judgeId(a.deps.judge!));
    expect(aggregates).toMatchObject({ missing: 0, unjudged: 0 });
  });

  it("keep repetitions independent: each worker set answers every repetition exactly once", async () => {
    const a = worker("A", { answerMs: 5, judgeMs: 5 });
    const b = worker("B", { answerMs: 5, judgeMs: 5 });
    const [ra] = await Promise.all([runEval(plan([1, 2]), a.deps), runEval(plan([1, 2]), b.deps)]);
    expect(new Set(ra.runs.map((r) => r.runId)).size).toBe(2);
    expect(a.answer.stats.generates + b.answer.stats.generates).toBe(items.length * 2);
  });
});

describe("judgments are bound to the grading input", () => {
  it("doesn't attach a judgment made from a different input, and re-judges the stored answer", async () => {
    const a = worker("A", { answerMs: 0, judgeMs: 0 });
    const first = await runEval(
      { ...plan(), items: items.slice(0, 1) },
      { ...a.deps, judge: null },
    );
    const runId = first.runs[0]!.runId;
    const key = judgeId(a.deps.judge!);
    // A stale verdict: two sentences judged, for an input that isn't the stored one-sentence answer.
    await a.deps.store.saveJudgment(runId, "a1", key, {
      status: "done",
      inputHash: "not-the-stored-input",
      verdict: {
        rubric: "v1",
        key_points: [{ index: 0, present: false }],
        sentences: [
          { index: 0, supported: false },
          { index: 1, supported: false },
        ],
      },
    });
    const before = await scoreRun(a.deps.store, runId, items.slice(0, 1), key);
    expect(before.aggregates.unjudged).toBe(1);

    await runEval({ ...plan(), items: items.slice(0, 1) }, a.deps);
    const after = await scoreRun(a.deps.store, runId, items.slice(0, 1), key);
    expect(after.aggregates).toMatchObject({ unjudged: 0, correctness: 1 });
    expect(a.answer.stats.generates).toBe(1); // the stored answer was judged, not regenerated
  });
});

describe("interrupted ownership", () => {
  it("skips work another worker owns, then takes it over once that worker's connection is gone", async () => {
    const a = worker("A", { answerMs: 0, judgeMs: 0 });
    const store = new EvalStore(pool);
    const probe = await runEval({ ...plan(), items: [] }, a.deps); // registers the run
    const runId = probe.runs[0]!.runId;
    // Another worker holds a1's answer lease and then dies mid-answer.
    const leases = await import("../../src/lib/eval/leases");
    const other = await leases.WorkLeases.open(pool);
    expect(await other.claim(leases.answerKey(runId, "a1"))).toBe(true);

    const busy = await runEval(plan(), a.deps);
    expect(busy.runs[0]!.busy).toBe(1);
    expect((await store.answers(runId)).has("a1")).toBe(false);

    await other.abandon(); // the connection drops, as when a process crashes
    await runEval(plan(), a.deps);
    const { aggregates } = await scoreRun(store, runId, items, judgeId(a.deps.judge!));
    expect(aggregates).toMatchObject({ missing: 0, unjudged: 0 });
    for (const p of await storedPairs(runId, judgeId(a.deps.judge!))) {
      expect(p.judgedSentences).toBe(p.answerSentences);
    }
    // Judging binds to the stored answer's input.
    const stored = (await store.answers(runId)).get("a1")!.outcome!;
    expect(judgeInputFor(items[0]!, stored, a.deps.judge!.rubric).sentences).toHaveLength(1);
  });
});
