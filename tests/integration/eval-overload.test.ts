// An overloaded free tier: answers that time out and verdicts that get 503s. The harness stops
// after a few such failures in a row instead of spending the day's quota, and a later run
// continues. Fake models on the test database; no provider call.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { pricingFor } from "../../src/lib/cost/pricing";
import { QuotaTracker, withQuota, type QuotaGroup } from "../../src/lib/cost/quota";
import { SpendGuard, stackBudgets } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { buildLock, type EvalItem } from "../../src/lib/eval/dataset";
import { cachedEmbedder } from "../../src/lib/eval/embed-cache";
import { CONFIGS } from "../../src/lib/eval/experiments";
import { RUBRIC_V1 } from "../../src/lib/eval/judge";
import { runEval, type EvalDeps } from "../../src/lib/eval/runner";
import { EvalStore } from "../../src/lib/eval/store";
import { ingestPages } from "../../src/lib/ingest/ingest";
import { ProviderError, ProviderTimeoutError } from "../../src/lib/llm/errors";
import { makeItem } from "../helpers/eval-items";
import { createFakeChat } from "../helpers/fake-chat";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
const items: EvalItem[] = ["a1", "a2", "a3", "a4"].map((id) => makeItem({ id, split: "dev" }));
const lock = buildLock(items, ["a1"], "seed", new Date("2026-10-20T00:00:00Z"), []);
const plan = {
  items,
  fixtures: [],
  lock,
  config: { ...CONFIGS.baseline!, corpus: "test" },
  repetitions: [1],
};
let pool: pg.Pool;

const timeout = () => new ProviderTimeoutError("Gemini did not finish within 90000 ms");
const busy = () => new ProviderError("Gemini returned 503: high demand", 503, true);

/** An answer model that fails the calls `fails` picks, and otherwise answers with a citation. */
const answerModel = (fails: (call: number) => Error | null = () => null) =>
  createFakeChat((_request, call) => {
    const err = fails(call);
    if (err) throw err;
    return { text: "Use CREATE INDEX with CONCURRENTLY [S1]." };
  });

/** A judge that fails the calls `fails` picks, and otherwise says yes to everything. */
const judgeModel = (fails: (call: number) => Error | null = () => null) =>
  createFakeChat((request, call) => {
    const err = fails(call);
    if (err) throw err;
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

const group = (name: string): QuotaGroup => ({
  name,
  tier: "free",
  limits: {
    perDay: 100,
    perMinute: 1000,
    checkedOn: "2026-10-20",
    source: "test",
    tier: "free",
    project: "test",
  },
});

function deps(
  answer: ReturnType<typeof answerModel>,
  judge: ReturnType<typeof judgeModel>,
  over: Partial<EvalDeps> = {},
): EvalDeps {
  return {
    pool,
    store: new EvalStore(pool),
    embedder: cachedEmbedder(pool, createFakeEmbedder("fake-hash-v1").embedder),
    embedPricing: FREE,
    chat: withQuota(answer.chat, new QuotaTracker(pool, group("answer"))),
    judge: {
      chat: withQuota(judge.chat, new QuotaTracker(pool, group("judge"))),
      rubric: RUBRIC_V1,
    },
    priceOf: pricingFor,
    budgetFor: () => stackBudgets([new SpendGuard(0.6), new LedgerBudget(pool, "m4-overload")]),
    retryBackoffMs: () => 0,
    ...over,
  };
}

const statuses = async (table: "eval_answers" | "eval_judgments") =>
  Object.fromEntries(
    (
      await pool.query<{ item_id: string; status: string }>(
        `SELECT item_id, status FROM ${table} ORDER BY item_id`,
      )
    ).rows.map((r) => [r.item_id, r.status]),
  );
const dispatches = async (name: string) =>
  (
    await pool.query<{ n: number }>(
      "SELECT count(*)::int AS n FROM quota_dispatches WHERE quota_group = $1",
      [name],
    )
  ).rows[0]!.n;

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 6 });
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
  await LedgerBudget.create(pool, "m4-overload", 10);
});

beforeEach(async () => {
  await pool.query(
    "TRUNCATE eval_runs, eval_answers, eval_judgments, query_embeddings, quota_dispatches, quota_adjustments",
  );
});

afterAll(async () => {
  await pool?.end();
});

describe("runEval on an overloaded provider", () => {
  it("stops answering after N overloaded items in a row, and a later run continues", async () => {
    const down = answerModel(() => timeout());
    const first = await runEval(plan, deps(down, judgeModel(), { overloadStopAfter: 2 }));
    expect(first.stoppedBy).toMatch(/answer model looks overloaded: 2 items in a row failed/);
    expect(await statuses("eval_answers")).toEqual({ a1: "error", a2: "error" }); // a3, a4 untouched
    expect(down.stats.generates).toBe(2); // the quota the rest of the day would have spent is kept
    expect(await dispatches("answer")).toBe(2);

    const later = await runEval(plan, deps(answerModel(), judgeModel(), { overloadStopAfter: 2 }));
    expect(later.stoppedBy).toBeNull();
    expect(await statuses("eval_answers")).toEqual({
      a1: "done",
      a2: "done",
      a3: "done",
      a4: "done",
    });
    expect(await statuses("eval_judgments")).toEqual({
      a1: "done",
      a2: "done",
      a3: "done",
      a4: "done",
    });
  });

  it("counts only failures in a row: a success in between resets the count", async () => {
    const flaky = answerModel((call) => (call === 1 || call === 3 ? timeout() : null));
    const result = await runEval(plan, deps(flaky, judgeModel(), { overloadStopAfter: 2 }));
    expect(result.stoppedBy).toBeNull();
    expect(await statuses("eval_answers")).toEqual({
      a1: "error",
      a2: "done",
      a3: "error",
      a4: "done",
    });
  });

  it("pauses judging after N overloaded verdicts in a row, while answering continues", async () => {
    const judge = judgeModel(() => busy());
    const result = await runEval(plan, deps(answerModel(), judge, { overloadStopAfter: 2 }));
    expect(result.stoppedBy).toMatch(
      /^answers complete; the judge looks overloaded: 2 verdicts in a row failed/,
    );
    expect(await statuses("eval_answers")).toEqual({
      a1: "done",
      a2: "done",
      a3: "done",
      a4: "done",
    });
    expect(await statuses("eval_judgments")).toEqual({ a1: "error", a2: "error" });
    expect(judge.stats.generates).toBe(6); // two verdicts, each tried three times (a 503 is retried)
  });

  it("tries every item when no limit is set, as before", async () => {
    const down = answerModel(() => timeout());
    const result = await runEval(plan, deps(down, judgeModel()));
    expect(result.stoppedBy).toBeNull();
    expect(await statuses("eval_answers")).toEqual({
      a1: "error",
      a2: "error",
      a3: "error",
      a4: "error",
    });
    expect(down.stats.generates).toBe(4);
  });
});
