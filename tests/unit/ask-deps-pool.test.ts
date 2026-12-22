// The dependencies /api/ask really runs on: getAskDeps, with the pool, budgets, quota and provider
// adapters it builds. A request must not keep a connection while its budget and quota wait for
// theirs from the same pool, or five requests at once take all five and none can finish.
//
// Only the edges are fake: the connections behind pg's real Pool, and the network (fetch).
import type { ClientBase, PoolConfig } from "pg";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { AskDeps, RequestSpend } from "../../src/lib/api/ask";
import { createFakeDatabase, inUse } from "../helpers/fake-database";

const fake = vi.hoisted(() => ({
  Connection: undefined as (new () => ClientBase) | undefined,
}));

vi.mock("pg", async (importOriginal) => {
  const actual = await importOriginal<typeof import("pg")>();
  class Pool extends actual.Pool {
    constructor(config?: PoolConfig) {
      super({
        ...config,
        Client: fake.Connection,
        idleTimeoutMillis: 0, // no timers left behind, so there's nothing to close
        // deps.ts sets no limit, so a starved request would hang the test instead of failing it.
        connectionTimeoutMillis: 1_000,
      });
    }
  }
  return { default: { Pool } };
});

const QUESTION = "Which index type handles range queries?";
const ANSWER = "B-trees handle range queries [S1].";

// Every setting readAppConfig reads, so a developer's own .env can't change these tests. Gemini
// is the provider with a counted quota, so its requests take connections at every step.
const SETTINGS = {
  DATABASE_URL: "postgres://fake.invalid/test",
  VOYAGE_API_KEY: "fake",
  EMBED_MODEL: "voyage-4",
  ANSWER_PROVIDER: "gemini",
  GEMINI_API_KEY: "fake",
  GEMINI_TIER: "free",
  ANSWER_BUDGET_NAME: "test",
  ANSWER_MODEL: "",
  ANSWER_EFFORT: "",
  ANSWER_PROTOCOL: "",
  ANSWER_FALLBACK_MODEL: "",
  ANSWER_MAX_TOKENS: "",
  ANSWER_TIMEOUT_MS: "",
  REQUEST_CAP_USD: "",
  RETRIEVAL_K: "",
  RETRIEVAL_MODE: "",
  DAILY_CAP_USD: "",
  RATE_LIMIT_PER_MINUTE: "",
  RATE_LIMIT_PER_DAY: "",
  CLIENT_IP_HEADER: "",
};

type Reply = (call: string, signal: AbortSignal) => Response | Promise<Response>;

/** What Voyage and Gemini answer, by the last part of the URL. The real adapters parse it. */
const reply: Reply = (call) => {
  if (call === "embeddings") {
    return Response.json({
      data: [{ embedding: Array(1024).fill(0.1), index: 0 }],
      usage: { total_tokens: 12 },
    });
  }
  if (call === "countTokens") return Response.json({ totalTokens: 1000 });
  if (call === "generateContent") {
    return Response.json({
      candidates: [{ content: { parts: [{ text: ANSWER }] }, finishReason: "STOP" }],
      usageMetadata: { promptTokenCount: 1000, candidatesTokenCount: 50, totalTokenCount: 1050 },
    });
  }
  throw new Error(`Unexpected call: ${call}`);
};

/** A fresh server process: deps.ts builds its context and dependencies once per process. */
async function startServer(respond: Reply = reply) {
  const { state, FakeConnection } = createFakeDatabase("voyage-4");
  fake.Connection = FakeConnection as unknown as new () => ClientBase;
  /** Connections in use when each provider call was made. */
  const held: Record<string, number> = {};
  const network = vi.fn<typeof fetch>(async (input, init) => {
    const call = /[^/:]+$/.exec(String(input))![0];
    held[call] = inUse(getServerContext().pool);
    return respond(call, init!.signal!);
  });
  vi.stubGlobal("fetch", network);
  vi.resetModules();
  const { getAskDeps, getServerContext } = await import("../../src/lib/api/deps");
  return { state, held, network, deps: getAskDeps(), pool: getServerContext().pool };
}

/** One question, run the way handleAsk runs it. */
async function ask(deps: AskDeps, signal = new AbortController().signal) {
  const spends: RequestSpend[] = [];
  const progress: string[] = [];
  const result = await deps
    .run(QUESTION, {
      signal,
      onProgress: (event) => progress.push(event.type === "status" ? event.phase : event.type),
      onSpend: (spend) => spends.push(spend),
    })
    .then(
      (outcome) => ({ kind: outcome.kind as string, error: null as unknown }),
      (error: unknown) => ({ kind: "error", error }),
    );
  return { ...result, spends, progress };
}

beforeEach(() => {
  for (const [name, value] of Object.entries(SETTINGS)) vi.stubEnv(name, value);
  vi.setSystemTime("2026-12-01T12:00:00Z"); // recorded prices expire; this one is still valid
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

// The first test also loads the provider SDKs, which can take a while.
describe("getAskDeps and the connection pool", { timeout: 20_000 }, () => {
  it("answers as many questions at once as the pool has connections", async () => {
    const { deps, pool, state } = await startServer();
    // Also the free tier's requests per minute: one more would wait for the next minute.
    const requests = 5;
    expect(pool.options.max).toBe(requests);

    const results = await Promise.all(Array.from({ length: requests }, () => ask(deps)));
    expect(results.map((r) => r.kind)).toEqual(Array(requests).fill("answer"));
    expect([inUse(pool), pool.waitingCount]).toEqual([0, 0]);

    // Every request reported its spend once, and the ledger counted the same total.
    expect(results.map((r) => r.spends.length)).toEqual(Array(requests).fill(1));
    const counted = results.reduce((sum, r) => sum + r.spends[0]!.countedUsd, 0);
    expect(counted).toBeGreaterThan(0);
    expect(state.spent).toBe(Math.round(counted * 1_000_000));
    expect(state.reserved).toBe(0);
    expect(state.events).toHaveLength(3 * requests); // embedding, token count, answer
    expect(state.events.every((e) => e.actual !== null)).toBe(true);
    expect(state.dispatches).toBe(requests);
  });

  it("holds no connection during a provider call", async () => {
    const { deps, held } = await startServer();
    const { kind, progress, spends } = await ask(deps);
    expect(kind).toBe("answer");
    expect(held).toEqual({ embeddings: 0, countTokens: 0, generateContent: 0 });
    expect(progress).toEqual(["retrieving", "sources", "generating", "validating"]);
    expect(spends.map((s) => s.calls.map((c) => c.label))).toEqual([
      ["embed query", "count answer input tokens", "answer"],
    ]);
  });

  type State = ReturnType<typeof createFakeDatabase>["state"];
  const refuse =
    (failing: string): Reply =>
    (call, signal) =>
      call === failing ? new Response("bad request", { status: 400 }) : reply(call, signal);

  it.each<[string, { respond?: Reply; arrange?: (state: State) => void }, object, string[]]>([
    [
      "the embedding call fails",
      { respond: refuse("embeddings") },
      { name: "ProviderError", status: 400 },
      ["embed query"],
    ],
    [
      "the answer call fails",
      { respond: refuse("generateContent") },
      { name: "ProviderError", status: 400 },
      ["embed query", "count answer input tokens", "answer"],
    ],
    [
      "a retrieval query fails",
      { arrange: (state) => (state.failOn = /embedding <=>/) },
      { code: "database_error" },
      ["embed query"],
    ],
    [
      "the budget refuses",
      { arrange: (state) => (state.capMicros = 0) },
      { name: "BudgetExceededError" },
      [],
    ],
    [
      "the database is unreachable",
      { arrange: (state) => (state.unreachable = true) },
      { code: "database_error" },
      [],
    ],
  ])("reports the spend once and keeps no connection when %s", async (_, setup, error, calls) => {
    const { deps, pool, state } = await startServer(setup.respond);
    setup.arrange?.(state);
    const result = await ask(deps);
    expect(result.error).toMatchObject(error);
    expect(result.spends).toHaveLength(1);
    expect(result.spends[0]!.calls.map((c) => c.label)).toEqual(calls);
    expect(result.spends[0]!.calls.every((c) => c.countedUsd !== null)).toBe(true);
    expect(state.reserved).toBe(0);
    expect([inUse(pool), pool.waitingCount]).toEqual([0, 0]);
  });

  it("opens no connection for a request that's already cancelled", async () => {
    const { deps, pool, network } = await startServer();
    const { error, spends } = await ask(deps, AbortSignal.abort());
    expect(error).toMatchObject({ name: "AbortError" });
    expect(spends).toEqual([{ countedUsd: 0, calls: [] }]);
    expect(network).not.toHaveBeenCalled();
    expect(pool.totalCount).toBe(0);
  });

  it("stops at a cancellation during a provider call, and counts that call in full", async () => {
    const client = new AbortController();
    const { deps, pool, network, state } = await startServer(
      (_, signal) =>
        new Promise((_, reject) => {
          signal.addEventListener("abort", () => reject(signal.reason));
          client.abort();
        }),
    );
    const { error, spends } = await ask(deps, client.signal);
    expect(error).toMatchObject({ name: "AbortError" });
    expect(network).toHaveBeenCalledOnce();
    expect(spends).toHaveLength(1);
    const [call, ...others] = spends[0]!.calls;
    expect(others).toEqual([]);
    expect(call!.reservedUsd).toBeGreaterThan(0);
    expect(call!.countedUsd).toBeGreaterThanOrEqual(call!.reservedUsd);
    expect(state.reserved).toBe(0);
    expect([inUse(pool), pool.waitingCount]).toEqual([0, 0]);
  });
});
