// GET /api/health on the test database: ready or not, and whether a question could be answered
// now. No provider is called.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { checkHealth, handleHealth, type HealthTarget } from "../../src/lib/api/health";
import { ConfigError } from "../../src/lib/config";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { ingestPages } from "../../src/lib/ingest/ingest";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
const NOW = new Date("2026-10-22T18:00:00Z"); // 11:00 Pacific
let pool: pg.Pool;

const target = (over: Partial<HealthTarget> = {}): HealthTarget => ({
  pool,
  corpus: "health",
  embedModel: "fake-hash-v1",
  dims: 1024,
  answerProvider: "gemini",
  answerModel: "gemini-3.8-flash",
  budgetName: "health-budget",
  ...over,
});
const check = (over: Partial<HealthTarget> = {}) =>
  checkHealth(target(over), { now: NOW, version: "abc1234" });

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
      corpus: "health",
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
  await LedgerBudget.create(pool, "health-budget", 1);
});

beforeEach(async () => {
  await pool.query("TRUNCATE quota_dispatches, quota_adjustments");
});

afterAll(async () => {
  await pool?.end();
});

describe("checkHealth", () => {
  it("is ok and can answer with the corpus ingested, an approved budget and free quota left", async () => {
    const report = await check();
    expect(report).toMatchObject({
      status: "ok",
      canAnswer: true,
      reasons: [],
      version: "abc1234",
      at: NOW.toISOString(),
      checks: {
        database: { ok: true },
        corpus: { ok: true, name: "health", embeddings: ["fake-hash-v1/1024"] },
        budget: { ok: true, name: "health-budget", remainingUsd: 1, stopped: false },
        quota: { ok: true, model: "gemini-3.8-flash", date: "2026-10-22", used: 0, limit: 20 },
      },
    });
    expect(report.checks.corpus.chunks).toBeGreaterThan(0);
    expect(report.checks.database.migrations).toBeGreaterThan(0);
  });

  it("is unavailable when the corpus is missing or embedded with another model", async () => {
    const missing = await check({ corpus: "nothing-here" });
    expect(missing).toMatchObject({ status: "unavailable", canAnswer: false });
    expect(missing.reasons).toContain('corpus "nothing-here" isn\'t ingested');
    const other = await check({ embedModel: "voyage-4" });
    expect(other).toMatchObject({ status: "unavailable", canAnswer: false });
    expect(other.reasons).toContain('corpus "health" isn\'t embedded with voyage-4/1024');
  });

  it("is unavailable, without throwing, when the database can't be reached", async () => {
    const unreachable = new pg.Pool({
      connectionString: "postgres://nobody:nothing@127.0.0.1:1/none",
      connectionTimeoutMillis: 500,
    });
    try {
      const report = await checkHealth(target({ pool: unreachable }), { now: NOW });
      expect(report).toMatchObject({
        status: "unavailable",
        canAnswer: false,
        checks: { database: { ok: false } },
      });
    } finally {
      await unreachable.end();
    }
  });

  it("stays ok but can't answer without an approved, unstopped budget", async () => {
    const none = await check({ budgetName: "never-approved" });
    expect(none).toMatchObject({ status: "ok", canAnswer: false });
    expect(none.reasons).toEqual(['no "never-approved" budget is approved']);

    await LedgerBudget.create(pool, "stopped-budget", 1);
    await pool.query("UPDATE spend_budgets SET stopped_reason = 'overrun' WHERE name = $1", [
      "stopped-budget",
    ]);
    const stopped = await check({ budgetName: "stopped-budget" });
    expect(stopped).toMatchObject({ status: "ok", canAnswer: false });
    expect(stopped.checks.budget).toMatchObject({ ok: false, stopped: true });
  });

  it("stays ok but can't answer once today's free quota is used up", async () => {
    await pool.query(
      `INSERT INTO quota_dispatches (quota_group, pacific_date, label, dispatched_at)
       SELECT 'gemini-3.8-flash', '2026-10-22', 'generate', $1 FROM generate_series(1, 20)`,
      [NOW],
    );
    const report = await check();
    expect(report).toMatchObject({
      status: "ok",
      canAnswer: false,
      checks: { quota: { ok: false, used: 20, limit: 20 } },
    });
    expect(report.reasons).toEqual(["gemini-3.8-flash's daily quota (free tier) is used up"]);
  });

  it("can't answer in paid mode until the paid limits are verified, whatever free quota is left", async () => {
    const report = await check({ tier: "paid" });
    expect(report).toMatchObject({
      status: "ok",
      canAnswer: false,
      checks: { quota: { ok: false, tier: "paid", limit: null, used: 0 } },
    });
    expect(report.reasons).toEqual(["gemini-3.8-flash's paid-tier limits aren't verified"]);
  });
});

describe("handleHealth", () => {
  it("answers 200 when ready and 503 when not, never cached", async () => {
    const ready = await handleHealth(() => target(), { now: NOW });
    expect(ready.status).toBe(200);
    expect(ready.headers.get("cache-control")).toBe("no-store");
    const notReady = await handleHealth(() => target({ corpus: "nothing-here" }), { now: NOW });
    expect(notReady.status).toBe(503);
  });

  it("reports missing settings by name as 503, without their values", async () => {
    const response = await handleHealth(() => {
      throw new ConfigError(["VOYAGE_API_KEY is not set"]);
    });
    expect(response.status).toBe(503);
    expect(await response.json()).toEqual({
      status: "unavailable",
      canAnswer: false,
      reasons: ["Missing or invalid settings in .env: VOYAGE_API_KEY is not set"],
      checks: null,
    });
  });

  it("keeps any other startup error's details out of the response", async () => {
    const response = await handleHealth(() => {
      throw new Error("getaddrinfo ENOTFOUND db.internal.example");
    });
    expect(response.status).toBe(503);
    const body = await response.json();
    expect(body.reasons).toEqual(["the server isn't configured"]);
    expect(JSON.stringify(body)).not.toContain("db.internal");
  });
});
