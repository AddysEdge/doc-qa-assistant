// Fix 5: cancelling while a request waits for free-tier quota must end promptly, send nothing,
// use no quota and cost $0; a request already sent keeps its conservative accounting.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { answerReservationUsd, budgetedChatCall } from "../../src/lib/answer/answer";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { pricingFor } from "../../src/lib/cost/pricing";
import { QuotaTracker, withQuota, type QuotaGroup } from "../../src/lib/cost/quota";
import { SpendGuard, stackBudgets } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { createGeminiChatModel } from "../../src/lib/llm/gemini";

let pool: pg.Pool;
const GROUP: QuotaGroup = {
  name: "cancel-test",
  tier: "free",
  limits: {
    perDay: 100,
    perMinute: 2,
    checkedOn: "2026-10-20",
    source: "test",
    tier: "free",
    project: "test",
  },
};

beforeAll(async () => {
  // The fake Gemini calls use the recorded 2026 Flash rates. Cancellation timers stay real.
  vi.useFakeTimers({ toFake: ["Date"], shouldAdvanceTime: true });
  vi.setSystemTime(new Date("2026-12-15T20:00:00Z"));

  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 6 });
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
  vi.useRealTimers();
  await pool?.end();
});

/** The production Gemini adapter on a fake fetch: countTokens answers; generateContent hangs. */
function gemini() {
  const generateCalls = vi.fn();
  const fetchFn = vi.fn<typeof fetch>(async (input, init) => {
    if (String(input).endsWith(":countTokens")) return Response.json({ totalTokens: 100 });
    generateCalls();
    return new Promise<Response>((_, reject) =>
      init?.signal?.addEventListener("abort", () => reject(init.signal!.reason)),
    );
  });
  const chat = createGeminiChatModel({
    apiKey: "k",
    model: "gemini-3.8-flash",
    maxTokens: 1000,
    thinkingLevel: "low",
    timeoutMs: 30_000,
    fetchFn,
  });
  return { chat, generateCalls };
}

function ask(chat: ReturnType<typeof gemini>["chat"], signal: AbortSignal) {
  const guard = new SpendGuard(1);
  const quota = new QuotaTracker(pool, GROUP);
  const pending = budgetedChatCall(
    withQuota(chat, quota),
    { system: "rules", userMessage: "question", signal },
    { budget: guard, priceOf: pricingFor, label: "answer", signal, backoffMs: () => 0 },
  );
  return { guard, quota, pending };
}

describe("cancelling a request that's waiting for quota", () => {
  it("ends promptly, sends nothing, uses no quota and releases the reservation at $0", async () => {
    const quota = new QuotaTracker(pool, GROUP);
    await quota.acquire("earlier 1");
    await quota.acquire("earlier 2"); // the per-minute window is now full for about 61 s
    const { chat, generateCalls } = gemini();
    const controller = new AbortController();
    const { guard, pending } = ask(chat, controller.signal);
    setTimeout(() => controller.abort(), 200);
    const started = performance.now();
    const error = await pending.catch((e: unknown) => e);
    expect(performance.now() - started).toBeLessThan(2_000);
    expect((error as Error).name).toBe("AbortError");
    expect(generateCalls).not.toHaveBeenCalled();
    expect((await quota.usage()).recorded).toBe(2);
    expect(guard.reservedUsd).toBe(0);
    expect(guard.spentUsd).toBe(0);
  }, 5_000);

  it("is noticed if it happens while another process holds the quota lock", async () => {
    const holder = await pool.connect();
    await holder.query("BEGIN");
    await holder.query("SELECT pg_advisory_xact_lock(hashtext($1))", [`quota:${GROUP.name}`]);
    const { chat, generateCalls } = gemini();
    const controller = new AbortController();
    const { guard, quota, pending } = ask(chat, controller.signal);
    setTimeout(() => controller.abort(), 100);
    setTimeout(() => void holder.query("COMMIT").finally(() => holder.release()), 400);
    const error = await pending.catch((e: unknown) => e);
    expect((error as Error).name).toBe("AbortError");
    expect(generateCalls).not.toHaveBeenCalled();
    expect((await quota.usage()).recorded).toBe(0);
    expect(guard.spentUsd).toBe(0);
    expect(guard.reservedUsd).toBe(0);
  }, 5_000);

  it("makes no reservation and uses no quota when cancelled before it starts", async () => {
    const { chat, generateCalls } = gemini();
    const controller = new AbortController();
    controller.abort();
    const { guard, quota, pending } = ask(chat, controller.signal);
    expect(((await pending.catch((e: unknown) => e)) as Error).name).toBe("AbortError");
    expect(generateCalls).not.toHaveBeenCalled();
    expect((await quota.usage()).recorded).toBe(0);
    expect(guard.spentUsd).toBe(0);
  });

  it("counts a request cancelled after it was sent at its full reservation, without a retry", async () => {
    const { chat, generateCalls } = gemini();
    const controller = new AbortController();
    const { guard, quota, pending } = ask(chat, controller.signal);
    await vi.waitFor(() => expect(generateCalls).toHaveBeenCalledTimes(1));
    controller.abort();
    expect(((await pending.catch((e: unknown) => e)) as Error).name).toBe("AbortError");
    expect(generateCalls).toHaveBeenCalledTimes(1);
    expect((await quota.usage()).recorded).toBe(1);
    expect(guard.spentUsd).toBeGreaterThan(0); // the whole reservation: it may have been billed
    expect(guard.reservedUsd).toBe(0);
  }, 5_000);
});

// Between acquiring quota and the provider call there are several awaits: the day's count, the
// per-minute window, recording the request, the commit, and the handoff to the adapter. These
// tests cancel at each one, deterministically, with a pool that runs a hook as each query's result
// comes back: the cancellation lands while that query was in flight.

/** The test pool, except that `after(sql)` runs as each transaction query returns. */
function barrierPool(after: (sql: string) => void): pg.Pool {
  const wrap = (client: pg.PoolClient) =>
    new Proxy(client, {
      get(target, prop) {
        const value = Reflect.get(target, prop) as unknown;
        if (prop === "query") {
          return async (...args: Parameters<pg.PoolClient["query"]>) => {
            const result = await (target.query as (...a: unknown[]) => Promise<unknown>)(...args);
            const sql = args[0];
            after(typeof sql === "string" ? sql : String((sql as { text?: string }).text));
            return result;
          };
        }
        return typeof value === "function" ? value.bind(target) : value;
      },
    });
  return new Proxy(pool, {
    get(target, prop) {
      if (prop === "connect") return async () => wrap(await target.connect());
      const value = Reflect.get(target, prop) as unknown;
      return typeof value === "function" ? value.bind(target) : value;
    },
  });
}

/** Cancels the first time a query matching `pattern` returns (or its `nth` match). */
function cancelAfter(pattern: RegExp, controller: AbortController, nth = 1) {
  let seen = 0;
  return (sql: string) => {
    if (pattern.test(sql) && ++seen === nth) controller.abort();
  };
}

let ledgers = 0;
/** The per-request cap stacked on a fresh Postgres ledger, as the app and the harness run it. */
async function budgets() {
  const name = `cancel-ledger-${++ledgers}`;
  await LedgerBudget.create(pool, name, 1);
  const guard = new SpendGuard(1);
  return {
    guard,
    budget: stackBudgets([guard, new LedgerBudget(pool, name)]),
    ledger: async () => (await LedgerBudget.status(pool, name))!,
  };
}

describe("cancelling between quota acquisition and dispatch", () => {
  const BOUNDARIES: [string, RegExp][] = [
    ["the day's count", /count\(\*\) FROM quota_dispatches/],
    ["the per-minute window query", /ORDER BY dispatched_at DESC LIMIT 1 OFFSET/],
    ["recording the request", /INSERT INTO quota_dispatches/],
    ["the commit", /^COMMIT$/],
  ];

  it.each(BOUNDARIES)(
    "during %s: sends nothing, leaves no quota entry and costs nothing",
    async (_, pattern) => {
      const { chat, generateCalls } = gemini();
      const controller = new AbortController();
      const quota = new QuotaTracker(barrierPool(cancelAfter(pattern, controller)), GROUP);
      const { guard, budget, ledger } = await budgets();
      const error = await budgetedChatCall(
        withQuota(chat, quota),
        { system: "rules", userMessage: "question", signal: controller.signal },
        {
          budget,
          priceOf: pricingFor,
          label: "answer",
          signal: controller.signal,
          backoffMs: () => 0,
        },
      ).catch((e: unknown) => e);
      expect((error as Error).name).toBe("AbortError");
      expect(generateCalls).not.toHaveBeenCalled();
      expect((await new QuotaTracker(pool, GROUP).usage()).recorded).toBe(0);
      expect(guard.spentUsd).toBe(0);
      expect(guard.reservedUsd).toBe(0);
      expect(await ledger()).toMatchObject({ spentUsd: 0, reservedUsd: 0, openReservations: 0 });
    },
  );

  it("at the handoff to the adapter: the recorded request is released and costs nothing", async () => {
    const { chat: gem, generateCalls } = gemini();
    const controller = new AbortController();
    // Cancelled after the quota is acquired, as the adapter is called: the adapter's own last
    // check before fetch sees it.
    const chat = {
      ...gem,
      generate: (...args: Parameters<typeof gem.generate>) => {
        controller.abort();
        return gem.generate(...args);
      },
    };
    const { guard, budget, ledger } = await budgets();
    const error = await budgetedChatCall(
      withQuota(chat, new QuotaTracker(pool, GROUP)),
      { system: "rules", userMessage: "question", signal: controller.signal },
      {
        budget,
        priceOf: pricingFor,
        label: "answer",
        signal: controller.signal,
        backoffMs: () => 0,
      },
    ).catch((e: unknown) => e);
    expect((error as Error).name).toBe("AbortError");
    expect(generateCalls).not.toHaveBeenCalled();
    expect((await new QuotaTracker(pool, GROUP).usage()).recorded).toBe(0);
    expect(guard.spentUsd).toBe(0);
    expect(guard.reservedUsd).toBe(0);
    expect(await ledger()).toMatchObject({ spentUsd: 0, reservedUsd: 0, openReservations: 0 });
  });

  it("keeps a sent attempt counted and retries nothing once a retry is cancelled", async () => {
    // The first attempt reaches Gemini and gets a 503 (retryable); its retry is cancelled while
    // acquiring quota. The sent attempt keeps its quota entry and its full reservation.
    const generateCalls = vi.fn();
    const chat = createGeminiChatModel({
      apiKey: "k",
      model: "gemini-3.8-flash",
      maxTokens: 1000,
      thinkingLevel: "low",
      timeoutMs: 30_000,
      fetchFn: async (input) => {
        if (String(input).endsWith(":countTokens")) return Response.json({ totalTokens: 100 });
        generateCalls();
        return new Response("high demand", { status: 503 });
      },
    });
    const controller = new AbortController();
    const window = /ORDER BY dispatched_at DESC LIMIT 1 OFFSET/;
    const quota = new QuotaTracker(barrierPool(cancelAfter(window, controller, 2)), GROUP);
    const { guard, budget, ledger } = await budgets();
    const error = await budgetedChatCall(
      withQuota(chat, quota),
      { system: "rules", userMessage: "question", signal: controller.signal },
      {
        budget,
        priceOf: pricingFor,
        label: "answer",
        signal: controller.signal,
        backoffMs: () => 0,
      },
    ).catch((e: unknown) => e);
    expect((error as Error).name).toBe("AbortError");
    expect(generateCalls).toHaveBeenCalledTimes(1);
    expect((await new QuotaTracker(pool, GROUP).usage()).recorded).toBe(1);
    const sent = answerReservationUsd(100, chat, pricingFor);
    expect(guard.spentUsd).toBeCloseTo(sent, 6);
    expect(guard.reservedUsd).toBe(0);
    const status = await ledger();
    expect(status.spentUsd).toBeCloseTo(sent, 6);
    expect(status).toMatchObject({ reservedUsd: 0, openReservations: 0 });
  });
});
