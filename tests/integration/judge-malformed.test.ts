// A judge reply that is valid JSON but not an object (null, an array, a string, a number) is a
// malformed verdict like any other: one more call, then a JudgeError. It must never crash the
// parser. Every attempt counts against the judge's quota and the budget at its list price. The
// production Gemini adapter runs on a fake fetch, with the quota and the ledger on the test DB.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { pricingFor } from "../../src/lib/cost/pricing";
import { QuotaTracker, withQuota, type QuotaGroup } from "../../src/lib/cost/quota";
import { SpendGuard, stackBudgets } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { judgeAnswer, JudgeError, RUBRIC_V1, type JudgeInput } from "../../src/lib/eval/judge";
import { createGeminiChatModel } from "../../src/lib/llm/gemini";

let pool: pg.Pool;
const GROUP: QuotaGroup = {
  name: "judge-test",
  tier: "free",
  limits: {
    perDay: 100,
    perMinute: 100,
    checkedOn: "2026-10-20",
    source: "test",
    tier: "free",
    project: "test",
  },
};
const input: JudgeInput = {
  question: "How?",
  keyPoints: ["Use CONCURRENTLY", "Writes continue"],
  sentences: [{ text: "Use CONCURRENTLY [S1].", passages: [{ id: "S1", content: "Passage." }] }],
};
const GOOD = JSON.stringify({
  rubric: "v1",
  key_points: [
    { index: 0, present: true },
    { index: 1, present: false },
  ],
  sentences: [{ index: 0, supported: true }],
});

beforeAll(async () => {
  // Quota and ledger accounting use the recorded 2026 Flash rates for these fake replies.
  vi.useFakeTimers({ toFake: ["Date"], shouldAdvanceTime: true });
  vi.setSystemTime(new Date("2026-12-15T20:00:00Z"));

  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 4 });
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

/** The Gemini judge on a fake fetch that replies with `replies` in turn, each fully priced. */
function judge(replies: string[]) {
  const generates = vi.fn();
  const chat = createGeminiChatModel({
    apiKey: "k",
    model: "gemini-3.8-flash",
    maxTokens: 1000,
    thinkingLevel: "medium",
    timeoutMs: 30_000,
    responseMimeType: "application/json",
    fetchFn: async (url) => {
      if (String(url).endsWith(":countTokens")) return Response.json({ totalTokens: 200 });
      generates();
      return Response.json({
        candidates: [{ content: { parts: [{ text: replies.shift() }] }, finishReason: "STOP" }],
        usageMetadata: { promptTokenCount: 200, candidatesTokenCount: 20, totalTokenCount: 220 },
        modelVersion: "gemini-3.8-flash",
      });
    },
  });
  return { chat: withQuota(chat, new QuotaTracker(pool, GROUP)), generates };
}

let ledgers = 0;
async function run(replies: string[]) {
  const name = `judge-ledger-${++ledgers}`;
  await LedgerBudget.create(pool, name, 1);
  const guard = new SpendGuard(1);
  const { chat, generates } = judge(replies);
  const outcome = await judgeAnswer(input, {
    judge: { chat, rubric: RUBRIC_V1 },
    budget: stackBudgets([guard, new LedgerBudget(pool, name)]),
    priceOf: pricingFor,
    backoffMs: () => 0,
  }).catch((e: unknown) => e);
  return {
    outcome,
    generates: generates.mock.calls.length,
    quota: (await new QuotaTracker(pool, GROUP).usage()).recorded,
    guard,
    ledger: (await LedgerBudget.status(pool, name))!,
  };
}

describe("a judge reply that isn't a JSON object", () => {
  let perCall: number;
  beforeAll(async () => {
    const one = await run([GOOD]);
    perCall = (one.outcome as { costUsd: number }).costUsd;
    expect(perCall).toBeGreaterThan(0);
  });

  it("null, then a valid verdict: one retry, and both calls counted", async () => {
    const r = await run(["null", GOOD]);
    expect(r.outcome).toMatchObject({ attempts: 2, verdict: { rubric: "v1" } });
    expect(r.generates).toBe(2);
    expect(r.quota).toBe(2);
    const { costUsd, countedUsd } = r.outcome as { costUsd: number; countedUsd: number };
    expect(costUsd).toBeCloseTo(2 * perCall, 6);
    expect(countedUsd).toBeCloseTo(2 * perCall, 6);
    expect(r.guard.spentUsd).toBeCloseTo(2 * perCall, 6);
    expect(r.ledger.spentUsd).toBeCloseTo(2 * perCall, 6);
    expect(r.ledger).toMatchObject({ reservedUsd: 0, openReservations: 0 });
  });

  it("two unusable verdicts: a JudgeError after exactly two calls, both counted", async () => {
    const r = await run(["null", "null"]);
    expect(r.outcome).toBeInstanceOf(JudgeError);
    expect((r.outcome as Error).message).toMatch(/unusable twice: not a JSON object/);
    expect(r.generates).toBe(2);
    expect(r.quota).toBe(2);
    expect(r.guard.spentUsd).toBeCloseTo(2 * perCall, 6);
    expect(r.ledger.spentUsd).toBeCloseTo(2 * perCall, 6);
    expect(r.ledger).toMatchObject({ reservedUsd: 0, openReservations: 0 });
  });

  it.each([["[]"], ['[{"rubric":"v1"}]'], ['"v1"'], ["42"], ["true"], ["false"], ["0"]])(
    "%s, then a valid verdict: one retry, both calls counted",
    async (reply) => {
      const r = await run([reply, GOOD]);
      expect(r.outcome).toMatchObject({ attempts: 2 });
      expect(r.generates).toBe(2);
      expect(r.quota).toBe(2);
      expect(r.guard.spentUsd).toBeCloseTo(2 * perCall, 6);
    },
  );
});
