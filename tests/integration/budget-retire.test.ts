import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BudgetNotApprovedError, LedgerBudget } from "../../src/lib/cost/ledger";
import { SpendGuardStoppedError } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { WorkLeases } from "../../src/lib/eval/leases";

let pool: pg.Pool;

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
});

afterAll(async () => {
  await pool?.end();
});

const eventCount = async (name: string) =>
  Number(
    (
      await pool.query<{ n: string }>("SELECT count(*) AS n FROM spend_events WHERE budget = $1", [
        name,
      ])
    ).rows[0]!.n,
  );

describe("retiring a budget row", () => {
  it("stops all further reservations and keeps the cap, spending and events", async () => {
    await LedgerBudget.create(pool, "old-stage", 3.5);
    const budget = new LedgerBudget(pool, "old-stage");
    const r = await budget.reserve(0.5, "answer");
    await budget.settle(r, 0.25);
    const before = (await LedgerBudget.status(pool, "old-stage"))!;
    const events = await eventCount("old-stage");

    const after = await LedgerBudget.retire(
      pool,
      "old-stage",
      "M4 complete",
      new Date("2026-11-21T00:00:00Z"),
    );
    expect(after).toMatchObject({ capUsd: 3.5, spentUsd: 0.25, reservedUsd: 0, settledCalls: 1 });
    expect(after.spentUsd).toBe(before.spentUsd);
    expect(after.stoppedReason).toBe("retired 2026-11-21T00:00:00.000Z: M4 complete");
    expect(await eventCount("old-stage")).toBe(events);

    // Every instance, in any process, now refuses before anything is reserved.
    await expect(new LedgerBudget(pool, "old-stage").reserve(0.01, "answer")).rejects.toThrow(
      SpendGuardStoppedError,
    );
    expect(await eventCount("old-stage")).toBe(events);
    expect((await LedgerBudget.status(pool, "old-stage"))!.reservedUsd).toBe(0);
  });

  it("can't be undone or repeated", async () => {
    await expect(LedgerBudget.retire(pool, "old-stage", "again")).rejects.toThrow(
      /already stopped/,
    );
    expect((await LedgerBudget.status(pool, "old-stage"))!.stoppedReason).toMatch(/M4 complete$/);
  });

  it("is refused, with nothing changed, while a reservation is open", async () => {
    await LedgerBudget.create(pool, "in-flight", 1);
    const budget = new LedgerBudget(pool, "in-flight");
    const open = await budget.reserve(0.1, "verdict");
    await expect(LedgerBudget.retire(pool, "in-flight", "too early")).rejects.toThrow(
      /open reservations/,
    );
    expect((await LedgerBudget.status(pool, "in-flight"))!.stoppedReason).toBeNull();
    await budget.settle(open, 0.05);
    await expect(LedgerBudget.retire(pool, "in-flight", "done")).resolves.toMatchObject({
      spentUsd: 0.05,
    });
  });

  it("is refused while an eval worker holds a lease", async () => {
    await LedgerBudget.create(pool, "worker-busy", 1);
    const leases = await WorkLeases.open(pool);
    try {
      expect(await leases.claim("answer:run:item")).toBe(true);
      await expect(LedgerBudget.retire(pool, "worker-busy", "busy")).rejects.toThrow(
        /worker holds a lease/,
      );
      expect((await LedgerBudget.status(pool, "worker-busy"))!.stoppedReason).toBeNull();
    } finally {
      await leases.close();
    }
    await expect(LedgerBudget.retire(pool, "worker-busy", "idle now")).resolves.toMatchObject({
      stoppedReason: expect.stringMatching(/^retired /),
    });
  });

  it("needs an approved row and a reason", async () => {
    await expect(LedgerBudget.retire(pool, "never-created", "x")).rejects.toThrow(
      BudgetNotApprovedError,
    );
    await LedgerBudget.create(pool, "no-reason", 1);
    await expect(LedgerBudget.retire(pool, "no-reason", "  ")).rejects.toThrow(/needs a reason/);
    expect((await LedgerBudget.status(pool, "no-reason"))!.stoppedReason).toBeNull();
  });
});
