// Regressions for the health check: (A) today's daily cap must make canAnswer false, by the
// same Pacific-day rule reservations use; (B) a database failure after the first connection
// check must give a sanitized 503, never an exception.
import path from "node:path";
import pg from "pg";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { checkHealth, handleHealth, type HealthTarget } from "../../src/lib/api/health";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { ingestPages } from "../../src/lib/ingest/ingest";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
let pool: pg.Pool;

const target = (over: Partial<HealthTarget> = {}): HealthTarget => ({
  pool,
  corpus: "health-reg",
  embedModel: "fake-hash-v1",
  dims: 1024,
  answerProvider: "gemini",
  answerModel: "gemini-3.8-flash",
  budgetName: "demo",
  dailyCapUsd: 0.1,
  ...over,
});

/** Inserts one spend event for the "demo" budget, created `ago` before now. */
const spend = (micros: number, status: "settled" | "reserved", ago = "0 seconds") =>
  pool.query(
    `INSERT INTO spend_events (budget, label, reserved_micros, actual_micros, status, created_at, settled_at)
     VALUES ('demo', 'answer', $1, CASE WHEN $2 = 'settled' THEN $1::bigint END, $2,
             now() - $3::interval, CASE WHEN $2 = 'settled' THEN now() - $3::interval END)`,
    [micros, status, ago],
  );

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 4 });
  const client = await pool.connect();
  try {
    const { rows } = await client.query<{ db: string }>("SELECT current_database() AS db");
    if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
    await client.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
    await runMigrations(client, path.resolve("db/migrations"));
    const report = await ingestPages({
      client,
      corpus: "health-reg",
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
  await LedgerBudget.create(pool, "demo", 10);
});

beforeEach(async () => {
  await pool.query("DELETE FROM spend_events WHERE budget = 'demo'");
  await pool.query("TRUNCATE quota_dispatches, quota_adjustments");
});

afterAll(async () => {
  await pool?.end();
});

describe("A: the daily cap in the health check", () => {
  beforeEach(async () => {
    // The spend fixtures use PostgreSQL's now(), so checkHealth must use the same Pacific day.
    const { rows } = await pool.query<{ now: Date }>("SELECT now()");
    vi.useFakeTimers({ toFake: ["Date"], shouldAdvanceTime: true });
    vi.setSystemTime(rows[0]!.now);
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("can't answer once today's spending reaches DAILY_CAP_USD, settled at cost", async () => {
    await spend(60_000, "settled");
    await spend(40_000, "settled"); // exactly the $0.10 cap
    const report = await checkHealth(target());
    expect(report).toMatchObject({
      status: "ok",
      canAnswer: false,
      checks: { budget: { ok: false, today: { usedUsd: 0.1, capUsd: 0.1 } } },
    });
    expect(report.reasons).toEqual([
      'today\'s cap on the "demo" budget is used up; it resets at midnight Pacific',
    ]);
    const http = await handleHealth(() => target());
    expect(http.status).toBe(200); // ready, but can't answer
    expect(await http.json()).toMatchObject({ canAnswer: false });
  });

  it("counts an open reservation at its full amount, as reserve does", async () => {
    await spend(30_000, "settled");
    await spend(70_000, "reserved");
    expect((await checkHealth(target())).canAnswer).toBe(false);
  });

  it("still answers one micro-dollar under the cap, and ignores yesterday's spending", async () => {
    await spend(99_999, "settled");
    await spend(500_000, "settled", "2 days");
    const report = await checkHealth(target());
    expect(report).toMatchObject({
      canAnswer: true,
      checks: { budget: { ok: true, today: { usedUsd: 0.099999, capUsd: 0.1 } } },
    });
  });

  it("has no daily figure when no cap is set", async () => {
    await spend(500_000, "settled");
    const report = await checkHealth(target({ dailyCapUsd: null }));
    expect(report.canAnswer).toBe(true);
    expect(report.checks!.budget).not.toHaveProperty("today");
  });
});

describe("B: database failures after the connection check", () => {
  // A pool whose first `healthyQueries` queries go to the real database, then fail.
  const failingAfter = (healthyQueries: number) => {
    let n = 0;
    return {
      query: (...args: unknown[]) =>
        ++n <= healthyQueries
          ? (pool.query as (...a: unknown[]) => Promise<unknown>)(...args)
          : Promise.reject(
              new Error('connection to server at "10.0.0.5", port 5432 failed: password for docqa'),
            ),
    } as unknown as pg.Pool;
  };

  it.each([
    ["the corpus query", 2],
    ["the ledger query", 3],
    ["the daily-cap query", 4],
    ["the quota query", 5],
  ])("answers 503 with a sanitized reason when %s fails", async (_, healthy) => {
    const response = await handleHealth(() => target({ pool: failingAfter(healthy) }));
    expect(response.status).toBe(503);
    const body = await response.json();
    expect(body).toMatchObject({ status: "unavailable", canAnswer: false });
    expect(body.reasons).toContain("the database failed during the health check");
    expect(JSON.stringify(body)).not.toMatch(/10\.0\.0\.5|password|port 5432/);
  });

  it("never throws from checkHealth on a later failure", async () => {
    await expect(checkHealth(target({ pool: failingAfter(2) }))).resolves.toMatchObject({
      status: "unavailable",
      checks: { database: { ok: false } },
    });
  });
});
