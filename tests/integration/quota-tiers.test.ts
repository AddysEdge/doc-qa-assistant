// Free and paid Gemini tiers in the quota tracker: free is the default with its recorded limits;
// paid sends nothing until its own limits are verified; "unlimited" is explicit and different
// from unverified; the two tiers are counted apart. Fake models on the test database.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { toErrorEvent } from "../../src/lib/api/ask";
import {
  QUOTA_GROUPS,
  QuotaTracker,
  QuotaUnverifiedError,
  quotaGroupFor,
  withProviderQuota,
  withQuota,
  type QuotaGroup,
} from "../../src/lib/cost/quota";
import { callWithBudget, SpendGuard } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { createFakeChat } from "../helpers/fake-chat";

let pool: pg.Pool;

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
});

beforeEach(async () => {
  await pool.query("TRUNCATE quota_dispatches, quota_adjustments");
});

afterAll(async () => {
  await pool?.end();
});

const dispatches = async () =>
  (
    await pool.query<{ quota_group: string; n: number }>(
      "SELECT quota_group, count(*)::int AS n FROM quota_dispatches GROUP BY 1 ORDER BY 1",
    )
  ).rows;

/** A clock that only moves when the tracker waits. */
const fakeClock = () => {
  let t = new Date("2026-10-23T18:00:00Z").getTime();
  const waits: number[] = [];
  return {
    waits,
    now: () => new Date(t),
    sleep: async (ms: number) => {
      waits.push(ms);
      t += ms;
    },
  };
};

const verified = (perDay: number | "unlimited", perMinute: number | "unlimited"): QuotaGroup => ({
  name: "test-paid-model@paid",
  tier: "paid",
  limits: {
    perDay,
    perMinute,
    tier: "paid",
    project: "test",
    checkedOn: "2026-10-23",
    source: "test",
  },
});

describe("the recorded limits", () => {
  it("keeps the free tier as the default, with its recorded, dated limits", () => {
    expect(quotaGroupFor("gemini-3.8-flash")).toEqual(QUOTA_GROUPS.free["gemini-3.8-flash"]);
    expect(quotaGroupFor("gemini-3.8-flash").limits).toMatchObject({
      perDay: 20,
      perMinute: 5,
      tier: "free",
      project: "the maintainer's AI Studio project",
      checkedOn: "2026-10-18",
    });
  });

  it("leaves every paid limit unverified until it's read for this project, never copying free", () => {
    for (const group of Object.values(QUOTA_GROUPS.paid)) {
      expect(group).toMatchObject({ tier: "paid", limits: null });
      expect(group.name).toMatch(/@paid$/);
    }
    for (const group of Object.values(QUOTA_GROUPS.free)) {
      expect(group.limits?.tier).toBe("free");
    }
    expect(quotaGroupFor("gemini-3.6-flash", "paid")).toEqual({
      name: "gemini-3.6-flash@paid",
      tier: "paid",
      limits: null,
    });
  });
});

describe("paid mode before its limits are verified", () => {
  it("sends nothing: the attempt fails before dispatch, counts no quota and costs $0", async () => {
    const { chat, stats } = createFakeChat(() => ({ text: "ok" }));
    const paid = withProviderQuota(chat, "gemini", pool, "paid");
    const guard = new SpendGuard(1);
    const error = await callWithBudget(
      guard,
      { label: "answer", worstCaseUsd: 0.07 },
      async () => ({
        value: await paid.generate({ system: "s", userMessage: "u" }),
        actualUsd: 0.01,
      }),
    ).catch((e) => e);
    expect(error).toBeInstanceOf(QuotaUnverifiedError);
    expect(error).toMatchObject({ tier: "paid", dispatched: false });
    expect(error.message).toMatch(/paid-tier limits/);
    expect(stats.generates).toBe(0);
    expect(await dispatches()).toEqual([]);
    expect(guard.spentUsd).toBe(0);
    expect(guard.reservedUsd).toBe(0);
    // The demo says which tier is unverified rather than always saying "free".
    expect(toErrorEvent(error, false, false)).toMatchObject({
      code: "quota_unverified",
      message: expect.stringContaining("paid-tier limits"),
    });
  });
});

describe("verified limits, including explicit unlimited ones", () => {
  it("never stops a day with an unlimited daily limit, but still paces each minute", async () => {
    const clock = fakeClock();
    const tracker = new QuotaTracker(pool, verified("unlimited", 2), clock);
    for (let i = 0; i < 25; i++) await tracker.acquire(`call ${i}`);
    expect(await dispatches()).toEqual([{ quota_group: "test-paid-model@paid", n: 25 }]);
    expect(clock.waits.length).toBeGreaterThan(0); // 2 a minute forced waits
    const usage = await tracker.usage();
    expect(usage).toMatchObject({ used: 25, limit: "unlimited", tier: "paid" });
  });

  it("doesn't wait at all with an unlimited per-minute limit, and still stops the day", async () => {
    const clock = fakeClock();
    const tracker = new QuotaTracker(pool, verified(3, "unlimited"), clock);
    for (let i = 0; i < 3; i++) await tracker.acquire(`call ${i}`);
    await expect(tracker.acquire("call 3")).rejects.toMatchObject({
      name: "QuotaExhaustedError",
      limit: 3,
    });
    expect(clock.waits).toEqual([]);
  });

  it("counts paid requests apart from free ones, so a day's free counts stay as they were", async () => {
    const { chat } = createFakeChat(() => ({ text: "ok" }));
    const free = withQuota(chat, new QuotaTracker(pool, quotaGroupFor("gemini-3.8-flash")));
    const paid = withQuota(chat, new QuotaTracker(pool, verified("unlimited", "unlimited")));
    await free.generate({ system: "s", userMessage: "u" });
    await paid.generate({ system: "s", userMessage: "u" });
    await paid.generate({ system: "s", userMessage: "u" });
    expect(await dispatches()).toEqual([
      { quota_group: "gemini-3.8-flash", n: 1 },
      { quota_group: "test-paid-model@paid", n: 2 },
    ]);
  });
});
