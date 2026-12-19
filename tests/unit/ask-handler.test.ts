import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from "vitest";
import { AnswerError, type AnswerOutcome } from "../../src/lib/answer/answer";
import { REFUSAL_TEXT } from "../../src/lib/answer/refusal";
import { handleAsk, type AskDeps } from "../../src/lib/api/ask";
import { BudgetNotApprovedError, DailyCapReachedError } from "../../src/lib/cost/ledger";
import { BudgetExceededError, SpendGuardStoppedError } from "../../src/lib/cost/spend-guard";
import { ProviderError, ProviderTimeoutError } from "../../src/lib/llm/errors";
import { readSse, type SseMessage } from "../../src/lib/sse";

const source = {
  id: "S1",
  chunkId: "1",
  title: "Index Types",
  headingPath: ["Index Types", "B-Tree"],
  url: "https://www.postgresql.org/docs/18/indexes-types.html#INDEXES-TYPES-BTREE",
  content: "B-trees can handle equality and range queries.",
};

const outcome = (over: Partial<AnswerOutcome> = {}): AnswerOutcome => ({
  kind: "answer",
  text: "B-trees handle range queries [S1].",
  refusalReason: null,
  sources: [source],
  check: {
    ok: true,
    isRefusal: false,
    citedIds: ["S1"],
    forgedIds: [],
    citationCount: 1,
    forgedCount: 0,
    sentenceCount: 1,
    uncitedSentences: [],
    failures: [],
  },
  rawText: "B-trees handle range queries [S1].",
  stopReason: "end_turn",
  refusalCategory: null,
  model: { requested: "claude-opus-5-5", servedBy: "claude-opus-5-5", fallbackUsed: false },
  timings: {
    retrieval: { embedMs: 5, vectorMs: 2, ftsMs: 3, fuseMs: 0, totalMs: 11 },
    countMs: 4,
    generationMs: 900,
    validationMs: 1,
    totalMs: 920,
  },
  usage: {
    queryTokensEstimated: 6,
    queryEmbeddingTokens: 8,
    countedInputTokens: 1000,
    chat: [
      {
        kind: "message",
        model: "claude-opus-5-5",
        inputTokens: 1000,
        outputTokens: 80,
        cacheCreationInputTokens: 0,
        cacheReadInputTokens: 0,
      },
    ],
  },
  costUsd: { answer: 0.0056, queryEmbedding: 0.000001, reservation: 0.1 },
  spend: {
    countedUsd: 0.005601,
    calls: [
      { label: "embed query", reservedUsd: 0.000005, countedUsd: 0.000001 },
      { label: "count answer input tokens", reservedUsd: 0, countedUsd: 0 },
      { label: "answer", reservedUsd: 0.1, countedUsd: 0.0056 },
    ],
  },
  ...over,
});

const deps = (run: AskDeps["run"], over: Partial<AskDeps> = {}): AskDeps => ({
  run,
  deadlineMs: 10_000,
  ...over,
});

const post = (body: unknown, init: RequestInit = {}) =>
  new Request("http://localhost/api/ask", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: typeof body === "string" ? body : JSON.stringify(body),
    ...init,
  });

async function events(response: Response): Promise<SseMessage[]> {
  const all: SseMessage[] = [];
  for await (const m of readSse(response.body!)) all.push(m);
  return all;
}

// Tests that don't pass a logger use the default one, which writes to stdout: keep it quiet.
let consoleLog: MockInstance;
beforeEach(() => {
  consoleLog = vi.spyOn(console, "log").mockImplementation(() => {});
});
afterEach(() => {
  consoleLog.mockRestore();
});

describe("POST /api/ask request validation", () => {
  const getDeps = vi.fn(() => deps(async () => outcome()));

  it.each([
    ["not JSON", post("{nope"), 400, "invalid_json"],
    ["no question", post({ q: "x" }), 400, "invalid_question"],
    ["a non-string question", post({ question: 42 }), 400, "invalid_question"],
    ["a too-short question", post({ question: "  a " }), 400, "question_too_short"],
    ["a too-long question", post({ question: "x".repeat(1001) }), 400, "question_too_long"],
  ])("rejects %s with %i before touching any provider", async (_, request, status, code) => {
    const response = await handleAsk(request, getDeps);
    expect(response.status).toBe(status);
    expect(await response.json()).toMatchObject({ code });
    expect(getDeps).not.toHaveBeenCalled();
  });

  it("rejects a non-JSON content type", async () => {
    const request = new Request("http://localhost/api/ask", { method: "POST", body: "question=x" });
    expect((await handleAsk(request, getDeps)).status).toBe(415);
  });

  it("returns 503 with the reason when the server isn't configured", async () => {
    const response = await handleAsk(post({ question: "What is a B-tree?" }), () => {
      throw new Error("Missing or invalid settings in .env: ANTHROPIC_API_KEY is not set");
    });
    expect(response.status).toBe(503);
    expect(await response.json()).toMatchObject({ code: "not_configured" });
  });
});

describe("POST /api/ask SSE contract", () => {
  it("streams status and sources, then the answer, then done", async () => {
    const response = await handleAsk(post({ question: "What is a B-tree?" }), () =>
      deps(async (_, { onProgress }) => {
        onProgress({ type: "status", phase: "retrieving" });
        onProgress({ type: "sources", sources: [source] });
        onProgress({ type: "status", phase: "validating" });
        return outcome();
      }),
    );
    expect(response.headers.get("content-type")).toContain("text/event-stream");
    const all = await events(response);
    expect(all.map((m) => m.event)).toEqual(["status", "sources", "status", "answer", "done"]);
    expect(all[1]!.data).toEqual({
      sources: [
        {
          id: "S1",
          title: "Index Types",
          headingPath: source.headingPath,
          url: source.url,
          content: source.content,
        },
      ],
    });
    expect(all[3]!.data).toEqual({ text: "B-trees handle range queries [S1].", citedIds: ["S1"] });
    expect(all[4]!.data).toMatchObject({
      check: { ok: true, citationCount: 1, uncitedSentenceCount: 0 },
      usage: { inputTokens: 1000, outputTokens: 80 },
      calls: { answerAttempts: 1, failedAnswerAttempts: 0, servedIterations: 1 },
      costUsd: { answer: 0.0056, queryEmbedding: 0.000001, requestCounted: 0.005601 },
    });
  });

  it("sends a refusal with its reason, and never the raw model text or failed sentences", async () => {
    const raw = "SECRET UNVALIDATED TEXT without a citation.";
    const response = await handleAsk(post({ question: "What is a B-tree?" }), () =>
      deps(async () =>
        outcome({
          kind: "refusal",
          text: REFUSAL_TEXT,
          refusalReason: "validation_failed",
          rawText: raw,
          check: {
            ...outcome().check!,
            ok: false,
            failures: ["uncited_sentences"],
            uncitedSentences: [raw],
          },
        }),
      ),
    );
    const all = await events(response);
    expect(all.map((m) => m.event)).toEqual(["refusal", "done"]);
    expect(all[0]!.data).toEqual({ text: REFUSAL_TEXT, reason: "validation_failed" });
    expect(JSON.stringify(all)).not.toContain("SECRET UNVALIDATED TEXT");
    expect(all[1]!.data).toMatchObject({ check: { uncitedSentenceCount: 1 } });
  });

  it.each([
    [new BudgetNotApprovedError("m3-dev"), "budget_not_approved"],
    [new BudgetExceededError("cap"), "budget_exhausted"],
    [new DailyCapReachedError("today"), "daily_budget_exhausted"],
    [new SpendGuardStoppedError("overrun"), "budget_stopped"],
    [new ProviderTimeoutError("slow"), "provider_timeout"],
    [new ProviderError("503", 503, true), "provider_error"],
    [new AnswerError("database_error", "down"), "database_error"],
    [new AnswerError("corpus_not_ready", "empty"), "corpus_not_ready"],
    [new AnswerError("answer_incomplete", "cut"), "answer_incomplete"],
    [new Error("unexpected"), "internal_error"],
  ])("reports %s as an error event with code %s, never as a refusal", async (error, code) => {
    const response = await handleAsk(post({ question: "What is a B-tree?" }), () =>
      deps(async () => {
        throw error;
      }),
    );
    const all = await events(response);
    expect(all.map((m) => m.event)).toEqual(["error"]);
    expect(all[0]!.data).toMatchObject({ code });
    expect(JSON.stringify(all[0]!.data)).not.toContain("unexpected"); // internals stay in the log
  });

  it("aborts the work and reports cancellation when the client goes away", async () => {
    const client = new AbortController();
    let workSignal: AbortSignal | undefined;
    const response = await handleAsk(
      post({ question: "What is a B-tree?" }, { signal: client.signal }),
      () =>
        deps(
          (_, { signal }) =>
            new Promise((_, reject) => {
              workSignal = signal;
              signal.addEventListener("abort", () =>
                reject(new DOMException("aborted", "AbortError")),
              );
            }),
        ),
    );
    const reading = events(response);
    await vi.waitFor(() => expect(workSignal).toBeDefined());
    client.abort();
    const all = await reading;
    expect(workSignal!.aborted).toBe(true);
    expect(all.at(-1)).toMatchObject({ event: "error", data: { code: "cancelled" } });
  });

  it("stops the work at the request deadline", async () => {
    const response = await handleAsk(post({ question: "What is a B-tree?" }), () =>
      deps(
        (_, { signal }) =>
          new Promise((_, reject) =>
            signal.addEventListener("abort", () =>
              reject(new DOMException("timeout", "TimeoutError")),
            ),
          ),
        { deadlineMs: 30 },
      ),
    );
    expect((await events(response)).at(-1)).toMatchObject({
      event: "error",
      data: { code: "deadline_exceeded" },
    });
  });
});

describe("POST /api/ask request log", () => {
  const capture = () => {
    const lines: Record<string, unknown>[] = [];
    return { lines, log: (entry: Record<string, unknown>) => lines.push(entry) };
  };

  it("writes one line per answered request, named by the X-Request-Id header", async () => {
    const { lines, log } = capture();
    const response = await handleAsk(
      post({ question: "What is a B-tree?" }),
      () =>
        deps(async (_, { onProgress, onSpend }) => {
          onProgress({ type: "status", phase: "retrieving" });
          onProgress({ type: "status", phase: "generating" });
          onProgress({ type: "status", phase: "validating" });
          onSpend?.(outcome().spend);
          return outcome();
        }),
      { log },
    );
    await events(response);
    expect(lines).toHaveLength(1);
    expect(lines[0]).toMatchObject({
      requestId: response.headers.get("x-request-id"),
      status: 200,
      outcome: "answer",
      refused: false,
      check: { ok: true, citationCount: 1 },
      timingsMs: { retrieval: 11, generation: 900, total: 920 },
      usage: { inputTokens: 1000, outputTokens: 80 },
      calls: { answerAttempts: 1, failedAnswerAttempts: 0 },
      costUsd: { answer: 0.0056, requestCounted: 0.005601 },
    });
    expect(Object.keys(lines[0]!.phasesMs as object)).toEqual([
      "retrieving",
      "generating",
      "validating",
    ]);
  });

  it("logs a failed request's counted spend, provider status and where it stopped", async () => {
    const { lines, log } = capture();
    const failedCalls = [
      { label: "embed query", reservedUsd: 0.000005, countedUsd: 0.000001 },
      { label: "count answer input tokens", reservedUsd: 0, countedUsd: 0 },
      { label: "answer", reservedUsd: 0.07, countedUsd: 0.07 },
      { label: "answer (retry 1)", reservedUsd: 0.07, countedUsd: 0.07 },
    ];
    const response = await handleAsk(
      post({ question: "What is a B-tree?" }),
      () =>
        deps(async (_, { onProgress, onSpend }) => {
          onProgress({ type: "status", phase: "retrieving" });
          onProgress({ type: "status", phase: "generating" });
          onSpend?.({ countedUsd: 0.140001, calls: failedCalls });
          throw new ProviderError("Gemini returned 503: high demand", 503, true);
        }),
      { log },
    );
    const all = await events(response);
    expect(all.at(-1)).toMatchObject({ event: "error", data: { code: "provider_error" } });
    expect(lines).toEqual([
      expect.objectContaining({
        requestId: response.headers.get("x-request-id"),
        outcome: "error",
        code: "provider_error",
        error: "ProviderError",
        providerStatus: 503,
        detail: "ProviderError: Gemini returned 503: high demand",
        spend: { countedUsd: 0.140001, answerAttempts: 2, calls: failedCalls },
      }),
    ]);
    expect(Object.keys(lines[0]!.phasesMs as object)).toEqual(["retrieving", "generating"]);
  });

  it("logs a rejected request with its status and code, without building any dependency", async () => {
    const { lines, log } = capture();
    const getDeps = vi.fn(() => deps(async () => outcome()));
    const response = await handleAsk(post({ question: " a " }), getDeps, { log });
    expect(response.status).toBe(400);
    expect(getDeps).not.toHaveBeenCalled();
    expect(lines).toEqual([
      {
        requestId: response.headers.get("x-request-id"),
        status: 400,
        outcome: "rejected",
        code: "question_too_short",
      },
    ]);
  });

  it("logs a missing setting by name as a 503", async () => {
    const { lines, log } = capture();
    const response = await handleAsk(
      post({ question: "What is a B-tree?" }),
      () => {
        throw new Error("Missing or invalid settings in .env: GEMINI_API_KEY is not set");
      },
      { log },
    );
    expect(response.status).toBe(503);
    expect(response.headers.get("x-request-id")).toBe(lines[0]!.requestId);
    expect(lines[0]).toMatchObject({ status: 503, outcome: "rejected", code: "not_configured" });
  });
});

describe("POST /api/ask rate limit", () => {
  it("answers a question over the limit with 429 and Retry-After, and runs nothing", async () => {
    const lines: Record<string, unknown>[] = [];
    const run = vi.fn(async () => outcome());
    const response = await handleAsk(post({ question: "What is a B-tree?" }), () => deps(run), {
      log: (entry) => lines.push(entry),
      limit: () => ({ allowed: false, window: "minute", retryAfterSeconds: 42 }),
    });
    expect(response.status).toBe(429);
    expect(response.headers.get("retry-after")).toBe("42");
    expect(await response.json()).toMatchObject({ code: "rate_limited" });
    expect(run).not.toHaveBeenCalled();
    expect(lines).toEqual([
      expect.objectContaining({
        status: 429,
        outcome: "rejected",
        code: "rate_limited",
        window: "minute",
        retryAfterSeconds: 42,
      }),
    ]);
  });

  it("doesn't count a request that was invalid anyway", async () => {
    const limit = vi.fn(() => ({ allowed: true as const }));
    await handleAsk(post({ question: "x" }), () => deps(async () => outcome()), { limit });
    expect(limit).not.toHaveBeenCalled();
  });
});
