import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { toErrorEvent } from "../../src/lib/api/ask";
import {
  QuotaExhaustedError,
  QuotaTracker,
  QuotaUnverifiedError,
  withQuota,
  type QuotaGroup,
} from "../../src/lib/cost/quota";
import { callWithBudget, SpendGuard } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { ProviderError } from "../../src/lib/llm/errors";
import { createFakeChat } from "../helpers/fake-chat";

let pool: pg.Pool;
let other: pg.Pool; // a second "process"

const group = (perDay: number, perMinute = 100): QuotaGroup => ({
  name: "test-model",
  tier: "free",
  limits: {
    perDay,
    perMinute,
    checkedOn: "2026-10-19",
    source: "test",
    tier: "free",
    project: "test",
  },
});

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 6 });
  other = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 6 });
  const client = await pool.connect();
  try {
    const { rows } = await client.query<{ db: string }>("SELECT current_database() AS db");
    if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
    await client.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
    await runMigrations(client, path.resolve("db/migrations"));
  } finally {
    client.release();
  }
});

beforeEach(async () => {
  await pool.query("TRUNCATE quota_dispatches, quota_adjustments");
});

afterAll(async () => {
  await pool?.end();
  await other?.end();
});

describe("QuotaTracker", () => {
  it("counts every dispatched attempt, retries included, and refuses past the daily limit", async () => {
    const quota = new QuotaTracker(pool, group(3));
    const { chat } = createFakeChat((_, call) => {
      if (call < 3) throw new ProviderError("Gemini returned 503", 503, true);
      return { text: "ok" };
    });
    const guarded = withQuota(chat, quota);
    const guard = new SpendGuard(1);
    const ask = () =>
      callWithBudget(
        guard,
        { label: "answer", worstCaseUsd: 0.01, backoffMs: () => 0 },
        async () => ({
          value: await guarded.generate({ system: "s", userMessage: "u" }),
          actualUsd: 0.001,
        }),
      );

    await ask(); // two 503s, then a success: three requests
    expect((await quota.usage()).recorded).toBe(3);
    const spentBefore = guard.spentUsd;
    await expect(ask()).rejects.toBeInstanceOf(QuotaExhaustedError);
    expect(guard.spentUsd).toBeCloseTo(spentBefore, 9); // refused before dispatch: $0
    expect((await quota.usage()).recorded).toBe(3);
  });

  it("shares one count between processes, so together they can't pass the limit", async () => {
    const a = new QuotaTracker(pool, group(10));
    const b = new QuotaTracker(other, group(10));
    const results = await Promise.allSettled(
      Array.from({ length: 14 }, (_, i) => (i % 2 ? a : b).acquire(`call ${i}`)),
    );
    expect(results.filter((r) => r.status === "fulfilled")).toHaveLength(10);
    const refused = results.filter((r) => r.status === "rejected");
    expect(refused).toHaveLength(4);
    for (const r of refused) expect(r.reason).toBeInstanceOf(QuotaExhaustedError);
    expect((await a.usage()).recorded).toBe(10);
  });

  it("files requests under the Pacific day, which resets at midnight Pacific", async () => {
    let now = new Date("2026-10-19T06:59:59Z"); // 23:59:59 PDT on Oct 18
    const quota = new QuotaTracker(pool, group(1), { now: () => now });
    await quota.acquire("late on the 18th");
    await expect(quota.acquire("still the 18th")).rejects.toBeInstanceOf(QuotaExhaustedError);
    now = new Date("2026-10-19T07:00:00Z"); // midnight PDT: a new day
    await quota.acquire("the 19th");
    expect((await quota.usage("2026-10-18")).used).toBe(1);
    expect((await quota.usage("2026-10-19")).used).toBe(1);
  });

  it("waits for the per-minute window instead of exceeding it", async () => {
    let now = new Date("2026-10-19T17:00:00Z");
    const waits: number[] = [];
    const quota = new QuotaTracker(pool, group(100, 2), {
      now: () => now,
      sleep: async (ms) => {
        waits.push(ms);
        now = new Date(now.getTime() + ms);
      },
    });
    await quota.acquire("1");
    await quota.acquire("2");
    await quota.acquire("3"); // the window is full until the first one is a minute old
    expect(waits).toEqual([61_000]);
    expect((await quota.usage()).recorded).toBe(3);
  });

  it("reconciles up to what the dashboard showed, and never lowers a count", async () => {
    const quota = new QuotaTracker(pool, group(20), {
      now: () => new Date("2026-10-19T05:00:00Z"), // Oct 18, Pacific
    });
    await quota.acquire("a");
    await quota.acquire("b");
    expect(await quota.reconcile("2026-10-18", 11, "AI Studio showed 11")).toEqual({
      before: 2,
      after: 11,
    });
    expect(await quota.reconcile("2026-10-18", 4, "an older reading")).toEqual({
      before: 11,
      after: 11,
    });
    expect(await quota.usage("2026-10-18")).toMatchObject({ recorded: 2, adjusted: 9, used: 11 });
  });

  it("sends nothing to a group whose limits haven't been verified", async () => {
    const { chat, stats } = createFakeChat(() => ({ text: "ok" }));
    const guarded = withQuota(
      chat,
      new QuotaTracker(pool, { name: "unchecked", tier: "free", limits: null }),
    );
    const error = await guarded.generate({ system: "s", userMessage: "u" }).catch((e) => e);
    expect(error).toBeInstanceOf(QuotaUnverifiedError);
    expect(error).toMatchObject({ dispatched: false });
    expect(stats.generates).toBe(0);
    expect(toErrorEvent(error, false, false).code).toBe("quota_unverified");
    expect(toErrorEvent(new QuotaExhaustedError("g", "d", 20, 20), false, false).code).toBe(
      "quota_exhausted",
    );
  });
});
