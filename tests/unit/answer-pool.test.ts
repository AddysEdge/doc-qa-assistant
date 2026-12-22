// How answering a question uses the connection pool. pg's real Pool runs here, with its queueing,
// timeouts and release rules; only the connections behind it are fake, so there's no database.
// The code under test is production code: answerQuestion, hybridSearch, LedgerBudget, QuotaTracker
// and withTransaction. The fake database doesn't model row locks; ledger.test.ts and quota.test.ts
// cover those on Postgres.
import pg from "pg";
import { describe, expect, it, vi } from "vitest";
import { answerQuestion, type AnswerDeps } from "../../src/lib/answer/answer";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { pricingFor } from "../../src/lib/cost/pricing";
import { QuotaTracker, withQuota, type QuotaGroup } from "../../src/lib/cost/quota";
import { SpendGuard, stackBudgets } from "../../src/lib/cost/spend-guard";
import { ProviderError } from "../../src/lib/llm/errors";
import { createFakeChat } from "../helpers/fake-chat";
import { createFakeDatabase, inUse } from "../helpers/fake-database";
import { createFakeEmbedder } from "../helpers/fake-embedder";

const QUESTION = "Which index type handles range queries?";
const ANSWER = "B-trees handle range queries [S1].";
const QUOTA: QuotaGroup = {
  name: "fake",
  tier: "free",
  limits: {
    perDay: 1000,
    perMinute: "unlimited",
    tier: "free",
    project: "fake",
    checkedOn: "2026-01-01",
    source: "test",
  },
};

function setup(max: number, config: pg.PoolConfig = {}) {
  const { state, FakeConnection } = createFakeDatabase("fake-hash-v1");
  const pool = new pg.Pool({
    max,
    idleTimeoutMillis: 0, // no timers left behind, so there's nothing to close
    Client: FakeConnection as unknown as new () => pg.ClientBase,
    ...config,
  });
  const { embedder, stats: embedding } = createFakeEmbedder("fake-hash-v1");
  const { chat } = createFakeChat(() => ({ text: ANSWER }));
  /** One request's dependencies, with everything stored in Postgres sharing the pool. */
  const deps = (over: Partial<AnswerDeps> = {}): AnswerDeps => ({
    client: pool,
    embedder,
    embedPricing: { inputPerMTok: 1, outputPerMTok: 0 },
    priceOf: pricingFor,
    budget: stackBudgets([new SpendGuard(1), new LedgerBudget(pool, "test")]),
    corpus: "test",
    k: 8,
    retryBackoffMs: () => 0,
    ...over,
    chat: withQuota(over.chat ?? chat, new QuotaTracker(pool, QUOTA)),
  });
  return { state, pool, deps, embedder, embedding, chat };
}

/** Each transaction as the tables it touched, and whatever ran outside one. */
function replay(statements: { connection: number; sql: string }[]) {
  const open = new Map<number, string[]>();
  const transactions: Record<string, number> = {};
  const outside: string[] = [];
  for (const { connection, sql } of statements) {
    const current = open.get(connection);
    if (sql === "BEGIN") {
      open.set(connection, []);
    } else if (sql === "COMMIT") {
      const shape = current!.join(" > ");
      transactions[shape] = (transactions[shape] ?? 0) + 1;
      open.delete(connection);
    } else if (current) {
      const table = /spend_budgets|spend_events|quota_dispatches|pg_advisory_xact_lock/.exec(sql);
      current.push((table?.[0] ?? sql) + (sql.endsWith("FOR UPDATE") ? " FOR UPDATE" : ""));
    } else {
      outside.push(sql);
    }
  }
  return { transactions, outside, unfinished: open.size };
}

describe("answering with the pool", () => {
  it.each([
    [4, 1],
    [12, 5],
  ])("finishes %i concurrent requests on %i connection(s)", async (requests, max) => {
    const { state, pool, deps } = setup(max);
    const outcomes = await Promise.all(
      Array.from({ length: requests }, () => answerQuestion(QUESTION, deps())),
    );
    expect(outcomes.map((o) => o.kind)).toEqual(Array(requests).fill("answer"));
    expect(pool.totalCount).toBeLessThanOrEqual(max);
    expect([inUse(pool), pool.waitingCount]).toEqual([0, 0]);

    // The ledger holds exactly what the requests counted, with nothing left reserved.
    const counted = outcomes.reduce((sum, o) => sum + o.spend.countedUsd, 0);
    expect(counted).toBeGreaterThan(0);
    expect(state.spent).toBe(Math.round(counted * 1_000_000));
    expect(state.reserved).toBe(0);
    expect(state.events).toHaveLength(3 * requests); // embedding, token count, answer
    expect(state.events.every((e) => e.actual !== null)).toBe(true);
    expect(state.dispatches).toBe(requests);

    // Each reservation, settlement and quota check is still one transaction on one connection,
    // with no other request's statement inside it. Only retrieval's four reads run outside one.
    const { transactions, outside, unfinished } = replay(state.statements);
    expect(transactions).toEqual({
      "spend_budgets FOR UPDATE > spend_events > spend_budgets": 3 * requests,
      "spend_events > spend_budgets": 3 * requests,
      "pg_advisory_xact_lock > quota_dispatches > quota_dispatches": requests,
    });
    expect(outside).toHaveLength(4 * requests);
    expect(outside.every((sql) => sql.includes("FROM chunks"))).toBe(true);
    expect(unfinished).toBe(0);
  });

  it("holds no connection during a provider call", async () => {
    const { pool, deps, embedder, chat } = setup(5);
    const held: Record<string, number> = {};
    const outcome = await answerQuestion(
      QUESTION,
      deps({
        embedder: {
          ...embedder,
          embed: (...args) => {
            held.embed = inUse(pool);
            return embedder.embed(...args);
          },
        },
        chat: {
          ...chat,
          countInputTokens: (request) => {
            held.count = inUse(pool);
            return chat.countInputTokens(request);
          },
          generate: (...args) => {
            held.generate = inUse(pool);
            return chat.generate(...args);
          },
        },
      }),
    );
    expect(outcome.kind).toBe("answer");
    expect(held).toEqual({ embed: 0, count: 0, generate: 0 });
  });

  const failure = () => Promise.reject(new ProviderError("down", 500, false));

  it.each<[string, (s: ReturnType<typeof setup>) => Partial<AnswerDeps>, object, number]>([
    [
      "the embedding call fails",
      (s) => ({ embedder: { ...s.embedder, embed: failure } }),
      { name: "ProviderError" },
      1,
    ],
    [
      "the answer call fails",
      (s) => ({ chat: { ...s.chat, generate: failure } }),
      { name: "ProviderError" },
      3,
    ],
    [
      "a retrieval query fails",
      (s) => {
        s.state.failOn = /embedding <=>/;
        return {};
      },
      { code: "database_error" },
      1,
    ],
    [
      "a transaction fails",
      (s) => {
        s.state.failOn = /^INSERT INTO spend_events/;
        return {};
      },
      { code: "database_error" },
      0,
    ],
    [
      "the budget refuses",
      (s) => {
        s.state.capMicros = 0;
        return {};
      },
      { name: "BudgetExceededError" },
      0,
    ],
  ])("returns every connection when %s", async (_, arrange, error, events) => {
    const s = setup(1); // a leaked connection would leave the pool with none
    await expect(answerQuestion(QUESTION, s.deps(arrange(s)))).rejects.toMatchObject(error);
    expect([inUse(s.pool), s.pool.waitingCount]).toEqual([0, 0]);
    // Whatever was reserved is settled, a failed provider call at its full reservation.
    expect(s.state.reserved).toBe(0);
    expect(s.state.events).toHaveLength(events);
    expect(s.state.events.every((e) => e.actual !== null)).toBe(true);
    if ("name" in error && error.name === "ProviderError") {
      const last = s.state.events.at(-1)!;
      expect(last.reserved).toBeGreaterThan(0);
      expect(last.actual).toBeGreaterThanOrEqual(last.reserved); // costs round up
    }
  });

  it("returns every connection when the answer is refused", async () => {
    const { pool, deps, state } = setup(1);
    const { chat } = createFakeChat(() => ({ text: "No citation here." }));
    const outcome = await answerQuestion(QUESTION, deps({ chat }));
    expect(outcome).toMatchObject({ kind: "refusal", refusalReason: "validation_failed" });
    expect([inUse(pool), pool.waitingCount, state.reserved]).toEqual([0, 0, 0]);
  });
});

describe("answering with a connection held for the whole request", () => {
  // Why AnswerDeps.client says to pass the pool. The pool's own connection timeout bounds this
  // test. Without one, these requests would wait forever: nothing else interrupts that wait, not
  // even the request's deadline.
  it("starves once there are as many requests as connections", async () => {
    const max = 5;
    const { pool, deps, embedding } = setup(max, { connectionTimeoutMillis: 500 });
    const clients = await Promise.all(Array.from({ length: max }, () => pool.connect()));
    const results = Promise.allSettled(
      clients.map((client) =>
        answerQuestion(QUESTION, deps({ client })).finally(() => client.release()),
      ),
    );
    // Every connection is held by a request that's waiting for another one to reserve its budget.
    await vi.waitFor(() => expect(pool.waitingCount).toBe(max), { interval: 5 });
    expect(inUse(pool)).toBe(max);
    expect(embedding.calls).toBe(0);

    const failed = (await results).find((r) => r.status === "rejected");
    expect(failed?.reason).toMatchObject({
      code: "database_error",
      cause: { message: "timeout exceeded when trying to connect" },
    });
    expect([inUse(pool), pool.waitingCount]).toEqual([0, 0]);
  });
});
