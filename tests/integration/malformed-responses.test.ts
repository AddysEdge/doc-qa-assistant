// End-to-end regressions from the second M3 hardening review: the production Anthropic, Gemini
// and Voyage adapters on fake fetch, through answerQuestion, against the test database and the
// ledger.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { answerQuestion, answerReservationUsd, type AnswerDeps } from "../../src/lib/answer/answer";
import { toErrorEvent } from "../../src/lib/api/ask";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { costUsd, pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard, stackBudgets } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { ingestPages } from "../../src/lib/ingest/ingest";
import { createAnthropicChatModel } from "../../src/lib/llm/anthropic";
import { ProviderTimeoutError } from "../../src/lib/llm/errors";
import { createGeminiChatModel } from "../../src/lib/llm/gemini";
import { createVoyageEmbedder } from "../../src/lib/llm/voyage";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { answerStream } from "../helpers/anthropic-sse";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";
import { stalledBody } from "../helpers/stalled-fetch";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
const QUESTION = "Which index type handles equality and range queries on sortable data?";
const COUNTED_INPUT = 1000;
let client: pg.Client;
let pool: pg.Pool;
const { embedder } = createFakeEmbedder("fake-hash-v1");

beforeAll(async () => {
  client = new pg.Client({ connectionString: requireEnv("TEST_DATABASE_URL") });
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 4 });
  await client.connect();
  const { rows } = await client.query<{ db: string }>("SELECT current_database() AS db");
  if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
  await client.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
  await runMigrations(client, path.resolve("db/migrations"));
  const report = await ingestPages({
    client,
    corpus: "test",
    baseUrl: FIXTURE_BASE_URL,
    pages: FIXTURE_PAGES.map(fixturePage),
    embedder,
    pricing: FREE,
    guard: new SpendGuard(1),
  });
  if (report.stopped) throw new Error(report.stopped);
});

afterAll(async () => {
  await client?.end();
  await pool?.end();
});

/** The production Anthropic adapter on a fake fetch: count_tokens, then the given answer stream. */
function anthropicWith(body: string) {
  return createAnthropicChatModel({
    apiKey: "k",
    model: "claude-opus-5-5",
    fallbackModel: null,
    maxTokens: 4000,
    effort: "medium",
    timeoutMs: 5000,
    fetchFn: async (input) =>
      String(input instanceof Request ? input.url : input).includes("count_tokens")
        ? Response.json({ input_tokens: COUNTED_INPUT })
        : new Response(body, { headers: { "content-type": "text/event-stream" } }),
  });
}

function deps(chat: AnswerDeps["chat"], over: Partial<AnswerDeps> = {}): AnswerDeps {
  return {
    client,
    embedder,
    embedPricing: FREE,
    chat,
    priceOf: pricingFor,
    budget: new SpendGuard(1),
    corpus: "test",
    k: 8,
    retryBackoffMs: () => 0,
    ...over,
  };
}

let ledgerCount = 0;
async function stackedBudget() {
  const name = `malformed-${++ledgerCount}`;
  await LedgerBudget.create(pool, name, 1);
  const guard = new SpendGuard(1);
  return { guard, name, budget: stackBudgets([guard, new LedgerBudget(pool, name)]) };
}

describe("issue 1: malformed Anthropic usage fails safely, end to end", () => {
  const reservation = answerReservationUsd(
    COUNTED_INPUT,
    { model: "claude-opus-5-5", fallbackModel: null, maxTokens: 4000 },
    pricingFor,
  );

  it.each([
    ["an empty usage object", {}, {}],
    ["a null input count", { input_tokens: null, output_tokens: 1 }, { output_tokens: 5 }],
    ["a missing output count", { input_tokens: 1000 }, {}],
    ["no usage at all", "absent", "absent"],
  ])(
    "%s: withholds the answer, counts the full reservation, stops the guard and the ledger",
    async (_, startUsage, deltaUsage) => {
      const { guard, name, budget } = await stackedBudget();
      const chat = anthropicWith(answerStream(startUsage, deltaUsage));
      const error = await answerQuestion(QUESTION, deps(chat, { budget })).catch((e: unknown) => e);
      expect(error).toMatchObject({ code: "accounting_error" });
      expect(toErrorEvent(error, false, false).code).toBe("accounting_error");
      expect(guard.stoppedReason).toBeDefined();
      expect(guard.spentUsd).toBeCloseTo(reservation, 6);
      const ledger = await LedgerBudget.status(pool, name);
      expect(ledger?.stoppedReason).toBeTruthy();
      expect(ledger).toMatchObject({ reservedUsd: 0, openReservations: 0 });
      expect(ledger?.spentUsd).toBeCloseTo(reservation, 6);
    },
  );

  it("serves a valid response whose optional cache counts are absent, and keeps budgets running", async () => {
    const { guard, name, budget } = await stackedBudget();
    const chat = anthropicWith(
      answerStream({ input_tokens: 1000, output_tokens: 1 }, { output_tokens: 100 }),
    );
    const outcome = await answerQuestion(QUESTION, deps(chat, { budget }));
    expect(outcome.kind).toBe("answer");
    expect(outcome.costUsd.answer).toBeCloseTo(0.006, 6);
    expect(guard.stoppedReason).toBeUndefined();
    expect((await LedgerBudget.status(pool, name))?.stoppedReason).toBeNull();
  });
});

describe("issue 2: a Voyage body that stalls after the headers, end to end", () => {
  it("fails as provider_timeout without a retry, counting the embedding at its reservation", async () => {
    const fetchFn = stalledBody();
    const stalling = createVoyageEmbedder({
      apiKey: "k",
      model: "fake-hash-v1",
      dims: 1024,
      fetchFn,
      timeoutMs: 50,
    });
    const pricing = { inputPerMTok: 1, outputPerMTok: 0 }; // non-zero, so the reservation shows
    const guard = new SpendGuard(1);
    const chat = anthropicWith(
      answerStream({ input_tokens: 1000, output_tokens: 1 }, { output_tokens: 1 }),
    );
    const error = await answerQuestion(
      QUESTION,
      deps(chat, { embedder: stalling, embedPricing: pricing, budget: guard }),
    ).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ProviderTimeoutError);
    expect(toErrorEvent(error, false, false).code).toBe("provider_timeout");
    expect(fetchFn).toHaveBeenCalledTimes(1);
    expect(guard.spentUsd).toBeCloseTo(costUsd(pricing, stalling.tokenUpperBound(QUESTION)), 6);
  }, 5000);
});

/** The production Gemini adapter on a fake fetch: countTokens, then the given generateContent body. */
function geminiWith(body: unknown) {
  return createGeminiChatModel({
    apiKey: "k",
    model: "gemini-4-argon",
    maxTokens: 8192,
    thinkingLevel: "low",
    timeoutMs: 5000,
    fetchFn: async (input) =>
      String(input).endsWith(":countTokens")
        ? Response.json({ totalTokens: COUNTED_INPUT })
        : Response.json(body),
  });
}

const geminiReply = (usageMetadata: Record<string, unknown>) => ({
  candidates: [
    {
      content: { parts: [{ text: "B-trees handle range queries [S1]." }] },
      finishReason: "STOP",
    },
  ],
  usageMetadata,
  modelVersion: "gemini-4-argon",
});

describe("the Gemini adapter, end to end", () => {
  // These tests check the adapter's accounting at the Argon rates recorded for November 2026
  // ($2/$10 per M), so they run on a day those rates covered. After their validUntil, pricingFor
  // fails closed instead of using a stale rate; tests/unit/gemini.test.ts covers that.
  const RECORDED_RATE_DAY = new Date("2026-11-15T12:00:00Z");
  beforeAll(() => {
    vi.useFakeTimers({ toFake: ["Date"], shouldAdvanceTime: true });
    vi.setSystemTime(RECORDED_RATE_DAY);
  });
  afterAll(() => {
    vi.useRealTimers();
  });

  // (1000 × 1.02 + 50) input at $2/M + twice the 8,192 output cap at $10/M.
  const reservation = (1070 * 2 + 16_384 * 10) / 1e6;

  it("serves a cited answer at its list price and keeps both budgets running", async () => {
    const { guard, name, budget } = await stackedBudget();
    const chat = geminiWith(
      geminiReply({
        promptTokenCount: 1000,
        candidatesTokenCount: 100,
        thoughtsTokenCount: 400,
        totalTokenCount: 1500,
      }),
    );
    const outcome = await answerQuestion(QUESTION, deps(chat, { budget }));
    expect(outcome.kind).toBe("answer");
    expect(outcome.costUsd.answer).toBeCloseTo((1000 * 2 + 500 * 10) / 1e6, 9);
    expect(outcome.costUsd.reservation).toBeCloseTo(reservation, 9);
    expect(guard.stoppedReason).toBeUndefined();
    const ledger = await LedgerBudget.status(pool, name);
    expect(ledger?.stoppedReason).toBeNull();
    expect(ledger?.spentUsd).toBeCloseTo(0.007, 6);
  });

  it("withholds an answer whose usage is missing, counts the reservation, stops both budgets", async () => {
    const { guard, name, budget } = await stackedBudget();
    const chat = geminiWith(geminiReply({ candidatesTokenCount: 100 }));
    const error = await answerQuestion(QUESTION, deps(chat, { budget })).catch((e: unknown) => e);
    expect(error).toMatchObject({ code: "accounting_error" });
    expect(guard.stoppedReason).toBeDefined();
    expect(guard.spentUsd).toBeCloseTo(reservation, 6);
    const ledger = await LedgerBudget.status(pool, name);
    expect(ledger?.stoppedReason).toBeTruthy();
    expect(ledger).toMatchObject({ reservedUsd: 0, openReservations: 0 });
    expect(ledger?.spentUsd).toBeCloseTo(reservation, 6);
  });
});
