import path from "node:path";
import pg from "pg";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import {
  BudgetNotApprovedError,
  DailyCapReachedError,
  LedgerBudget,
} from "../../src/lib/cost/ledger";
import { BudgetExceededError, SpendGuardStoppedError } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";

let pool: pg.Pool;

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 8 });
  const { rows } = await pool.query<{ db: string }>("SELECT current_database() AS db");
  if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
  await pool.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
  const client = await pool.connect();
  try {
    await runMigrations(client, path.resolve("db/migrations"));
  } finally {
    client.release();
  }
});

afterAll(async () => {
  await pool?.end();
});

describe("LedgerBudget", () => {
  it("refuses to spend from a budget nobody approved", async () => {
    await expect(new LedgerBudget(pool, "never-created").reserve(0.01, "x")).rejects.toThrow(
      BudgetNotApprovedError,
    );
  });

  it("enforces one cap across separate instances, as two processes would share it", async () => {
    await LedgerBudget.create(pool, "shared", 1);
    const first = new LedgerBudget(pool, "shared");
    const second = new LedgerBudget(pool, "shared");
    const a = await first.reserve(0.4, "a");
    await second.reserve(0.4, "b");
    await expect(first.reserve(0.4, "c")).rejects.toThrow(BudgetExceededError);
    await first.settle(a, 0.1);
    expect(await LedgerBudget.status(pool, "shared")).toMatchObject({
      capUsd: 1,
      spentUsd: 0.1,
      reservedUsd: 0.4,
      remainingUsd: 0.5,
      openReservations: 1,
      settledCalls: 1,
      stoppedReason: null,
    });
  });

  it("lets concurrent reservations through only while they fit", async () => {
    await LedgerBudget.create(pool, "race", 1);
    const budget = new LedgerBudget(pool, "race");
    const results = await Promise.allSettled(
      Array.from({ length: 5 }, (_, i) => budget.reserve(0.3, `r${i}`)),
    );
    expect(results.filter((r) => r.status === "fulfilled")).toHaveLength(3);
    expect((await LedgerBudget.status(pool, "race"))?.reservedUsd).toBeCloseTo(0.9);
  });

  it("won't settle the same reservation twice", async () => {
    await LedgerBudget.create(pool, "twice", 1);
    const budget = new LedgerBudget(pool, "twice");
    const r = await budget.reserve(0.1, "once");
    await budget.settle(r, 0.05);
    await expect(budget.settle(r, 0.05)).rejects.toThrow(/already settled/);
  });

  it("stops for good after an overrun, for every instance", async () => {
    await LedgerBudget.create(pool, "overrun", 5);
    const budget = new LedgerBudget(pool, "overrun");
    await budget.settle(await budget.reserve(0.1, "low estimate"), 0.3);
    await expect(new LedgerBudget(pool, "overrun").reserve(0.01, "next")).rejects.toThrow(
      SpendGuardStoppedError,
    );
    expect((await LedgerBudget.status(pool, "overrun"))?.stoppedReason).toMatch(/more than its/);
  });

  it("counts an invalid cost at the reservation and stops", async () => {
    await LedgerBudget.create(pool, "invalid", 5);
    const budget = new LedgerBudget(pool, "invalid");
    const r = await budget.reserve(0.2, "garbage");
    await expect(budget.settle(r, Number.NaN)).rejects.toThrow(SpendGuardStoppedError);
    expect(await LedgerBudget.status(pool, "invalid")).toMatchObject({ spentUsd: 0.2 });
  });

  it("won't silently change an existing cap", async () => {
    await expect(LedgerBudget.create(pool, "shared", 100)).rejects.toThrow(/already exists/);
    expect((await LedgerBudget.status(pool, "shared"))?.capUsd).toBe(1);
  });
});

describe("LedgerBudget with a daily cap (SPEC §4.9)", () => {
  beforeEach(async () => {
    // PostgreSQL timestamps the reservations. Use its clock to decide which Pacific day to count.
    const { rows } = await pool.query<{ now: Date }>("SELECT now()");
    vi.useFakeTimers({ toFake: ["Date"], shouldAdvanceTime: true });
    vi.setSystemTime(rows[0]!.now);
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("refuses a reservation that would pass today's cap: settled at cost, open at reservation", async () => {
    await LedgerBudget.create(pool, "daily", 10);
    const ledger = new LedgerBudget(pool, "daily", { dailyCapUsd: 0.1 });
    const first = await ledger.reserve(0.05, "first");
    await ledger.reserve(0.04, "second"); // 0.09 counted: both open, at their reservations
    await ledger.settle(first, 0.01); // 0.05 counted now
    const refused = ledger.reserve(0.06, "third");
    await expect(refused).rejects.toThrow(DailyCapReachedError);
    await expect(refused).rejects.toBeInstanceOf(BudgetExceededError);
    await ledger.reserve(0.05, "fourth"); // exactly at the cap is allowed
    const status = await LedgerBudget.status(pool, "daily");
    expect(status).toMatchObject({ openReservations: 2, stoppedReason: null }); // a refusal isn't a stop
  });

  it("counts only today's calls (Pacific day): yesterday's don't use up today's cap", async () => {
    await LedgerBudget.create(pool, "daily-yesterday", 10);
    await pool.query(
      `INSERT INTO spend_events (budget, label, reserved_micros, actual_micros, status, created_at, settled_at)
       VALUES ($1, 'yesterday', 500000, 500000, 'settled', now() - interval '2 days', now() - interval '2 days')`,
      ["daily-yesterday"],
    );
    const ledger = new LedgerBudget(pool, "daily-yesterday", { dailyCapUsd: 0.1 });
    await expect(ledger.reserve(0.1, "today")).resolves.toMatchObject({ label: "today" });
  });

  it("lets concurrent reservations pass the daily cap only while they fit", async () => {
    await LedgerBudget.create(pool, "daily-race", 10);
    const ledger = new LedgerBudget(pool, "daily-race", { dailyCapUsd: 0.1 });
    const results = await Promise.allSettled(
      Array.from({ length: 10 }, (_, i) => ledger.reserve(0.03, `r${i}`)),
    );
    expect(results.filter((r) => r.status === "fulfilled")).toHaveLength(3);
    expect(
      results.every((r) => r.status === "fulfilled" || r.reason instanceof DailyCapReachedError),
    ).toBe(true);
  });
});
