// Regression tests from the M3 hardening pass (issues 3-6) that need the test database.
// Each one failed before its fix.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { answerQuestion, type AnswerDeps } from "../../src/lib/answer/answer";
import { toDoneEvent } from "../../src/lib/api/events";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { costUsd, pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard, SpendGuardStoppedError, stackBudgets } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { ingestPages } from "../../src/lib/ingest/ingest";
import type { ChatRequest, ChatUsageEntry } from "../../src/lib/llm/chat";
import type { Embedder } from "../../src/lib/llm/embedder";
import { ProviderError } from "../../src/lib/llm/errors";
import { createFakeChat } from "../helpers/fake-chat";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
const QUESTION = "Which index type handles equality and range queries on sortable data?";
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

function depsWith(chat: AnswerDeps["chat"], over: Partial<AnswerDeps> = {}): AnswerDeps {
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

const firstSource = (request: ChatRequest) => /<source id="(S\d+)"/.exec(request.userMessage)![1]!;

describe("issue 3: cancellation reaches the query embedding", () => {
  it("makes no paid call at all when the request is already cancelled", async () => {
    const fresh = createFakeEmbedder("fake-hash-v1");
    const { chat, stats } = createFakeChat(() => ({ text: "unused [S1]." }));
    const budget = new SpendGuard(1);
    const controller = new AbortController();
    controller.abort();
    await expect(
      answerQuestion(QUESTION, depsWith(chat, { embedder: fresh.embedder, budget }), {
        signal: controller.signal,
      }),
    ).rejects.toThrow(/abort/i);
    expect(fresh.stats.calls).toBe(0);
    expect(stats.counts + stats.generates).toBe(0);
    expect([budget.spentUsd, budget.reservedUsd]).toEqual([0, 0]);
  });

  it("counts an embedding call cancelled mid-flight at its full reservation, and doesn't retry", async () => {
    const controller = new AbortController();
    let calls = 0;
    const hanging: Embedder = {
      model: "fake-hash-v1",
      dims: 1024,
      tokenUpperBound: (text) => text.length,
      embed: (_texts, _type, options) => {
        calls++;
        return new Promise((_, reject) =>
          options?.signal?.addEventListener("abort", () => reject(options.signal!.reason)),
        );
      },
    };
    const pricing = { inputPerMTok: 1, outputPerMTok: 0 }; // non-zero, so the reservation shows
    const budget = new SpendGuard(1);
    const { chat } = createFakeChat(() => ({ text: "unused [S1]." }));
    const pending = answerQuestion(
      QUESTION,
      depsWith(chat, { embedder: hanging, embedPricing: pricing, budget }),
      { signal: controller.signal },
    );
    await vi.waitFor(() => expect(calls).toBe(1));
    controller.abort();
    await expect(pending).rejects.toThrow(/abort/i);
    expect(calls).toBe(1);
    expect(budget.spentUsd).toBeCloseTo(costUsd(pricing, hanging.tokenUpperBound(QUESTION)), 6);
  }, 3000);
});

describe("issue 4: spend reporting after a failed attempt", () => {
  it("separates the answer's list price from everything the request counted", async () => {
    const { chat } = createFakeChat((req, call) => {
      if (call === 1) throw new ProviderError("Anthropic returned 529", 529, true);
      return { text: `B-trees handle range queries [${firstSource(req)}].` };
    });
    const budget = new SpendGuard(1);
    const outcome = await answerQuestion(QUESTION, depsWith(chat, { budget }));
    // The served answer: 1,000 input + 100 output tokens at $4 / $20 per MTok.
    expect(outcome.costUsd.answer).toBeCloseTo(0.006, 6);
    expect(outcome.spend.countedUsd).toBeCloseTo(budget.spentUsd, 6);
    expect(outcome.spend.countedUsd).toBeGreaterThan(0.006);
    const done = toDoneEvent(outcome);
    expect(done.costUsd.answer).toBeCloseTo(0.006, 6);
    expect(done.costUsd.requestCounted).toBeCloseTo(budget.spentUsd, 6);
    expect(done.calls).toMatchObject({ answerAttempts: 2, failedAnswerAttempts: 1 });
  });
});

describe("issue 5: unknown or invalid accounting fails safely", () => {
  const usageOf = (model: string, inputTokens = 1000, outputTokens = 100): ChatUsageEntry[] => [
    {
      kind: "message",
      model,
      inputTokens,
      outputTokens,
      cacheCreationInputTokens: 0,
      cacheReadInputTokens: 0,
    },
  ];

  it.each([
    ["an unpriced model", { servedBy: "claude-unknown-9", usage: usageOf("claude-unknown-9") }],
    [
      "a model that wasn't requested",
      { servedBy: "claude-opus-5", usage: usageOf("claude-opus-5-5") },
    ],
    ["negative token counts", { usage: usageOf("claude-opus-5-5", -1) }],
    ["no usage at all", { usage: [] }],
  ])("doesn't serve an answer with %s; counts the reservation and stops", async (_, over) => {
    const { chat } = createFakeChat((req) => ({
      text: `B-trees handle range queries [${firstSource(req)}].`,
      ...over,
    }));
    const budget = new SpendGuard(1);
    await expect(answerQuestion(QUESTION, depsWith(chat, { budget }))).rejects.toMatchObject({
      code: "accounting_error",
    });
    expect(budget.stoppedReason).toBeDefined();
    expect(budget.reservedUsd).toBe(0);
    expect(budget.spentUsd).toBeGreaterThan(0.006);
  });
});

describe("issue 6: stacked settlement with the persistent ledger", () => {
  it("settles the ledger when the per-request guard throws synchronously", async () => {
    await LedgerBudget.create(pool, "stacked", 1);
    const stacked = stackBudgets([new SpendGuard(1), new LedgerBudget(pool, "stacked")]);
    const reservation = await stacked.reserve(0.2, "answer");
    await expect(stacked.settle(reservation, Number.NaN)).rejects.toThrow(SpendGuardStoppedError);
    const status = await LedgerBudget.status(pool, "stacked");
    expect(status).toMatchObject({ reservedUsd: 0, openReservations: 0, spentUsd: 0.2 });
    expect(status?.stoppedReason).toMatch(/invalid cost/);
  });
});
