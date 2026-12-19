// The eval on Anthropic, end to end through the production adapter on a fake network: Haiku 5.5
// answers and a Sonnet 5.5 judge, each with its own key; the shared dispatch ceilings; the paid
// 402/429 stop from counting, answering and judging; unknown costs; cancellation; provenance; and
// a fresh run identity beside the Gemini run. No request leaves the process.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { budgetedChatCall } from "../../src/lib/answer/answer";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard, stackBudgets } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { buildLock, type EvalItem } from "../../src/lib/eval/dataset";
import { CONFIGS } from "../../src/lib/eval/experiments";
import { runCallSummary } from "../../src/lib/eval/call-summary";
import { judgeId, judgmentCallMetadata, RUBRIC_V1 } from "../../src/lib/eval/judge";
import { runEval, type EvalDeps } from "../../src/lib/eval/runner";
import { EvalStore, type JudgmentRecord } from "../../src/lib/eval/store";
import { ingestPages } from "../../src/lib/ingest/ingest";
import { ANSWER_UNITS_SCHEMA, UNITS_PROTOCOL } from "../../src/lib/answer/protocol";
import { protocolIdentity } from "../../src/lib/eval/identity";
import { createAnthropicChatModel } from "../../src/lib/llm/anthropic";
import { makeItem } from "../helpers/eval-items";
import { createFakeChat } from "../helpers/fake-chat";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
const ANSWER_TEXT = "Use CREATE INDEX with the CONCURRENTLY option [S1].";
// The same answer under the structured protocol, which the Anthropic adapter's answers use.
const ANSWER_UNITS = JSON.stringify({
  kind: "answer",
  units: [{ sentence: "Use CREATE INDEX with the CONCURRENTLY option.", sources: ["S1"] }],
});
let pool: pg.Pool;

const items: EvalItem[] = [
  makeItem({ id: "a1", split: "dev" }),
  makeItem({
    id: "a2",
    split: "dev",
    question: "Which CREATE INDEX option avoids locking out writes?",
  }),
  makeItem({
    id: "a3",
    split: "dev",
    question: "Can a B-tree index be built while inserts keep running?",
  }),
  makeItem({ id: "a4", split: "dev", question: "How is an index built without blocking writes?" }),
  makeItem({
    id: "a5",
    split: "dev",
    question: "Which option lets CREATE INDEX allow concurrent inserts?",
  }),
  makeItem({
    id: "a6",
    split: "dev",
    question: "Can CREATE INDEX run while the table is being written?",
  }),
];
const lock = buildLock(items, ["a1"], "seed", new Date("2026-10-20T00:00:00Z"), []);
const config = { ...CONFIGS.baseline!, corpus: "test" };
const plan = (n = 1) => ({
  items: items.slice(0, n),
  fixtures: [],
  lock,
  config,
  repetitions: [1],
});

/** What one fake request answers: success, an HTTP status, a malformed verdict or no usage. */
type Step = "ok" | number | "malformed" | "no-usage";
type Role = "answer" | "judge";

const sse = (events: object[]) =>
  events
    .map((e) => `event: ${(e as { type: string }).type}\ndata: ${JSON.stringify(e)}\n\n`)
    .join("");

function stream(model: string, text: string, usage: boolean) {
  const message: Record<string, unknown> = {
    id: "msg_1",
    type: "message",
    role: "assistant",
    model,
    content: [],
    stop_reason: null,
    stop_sequence: null,
    stop_details: null,
  };
  if (usage) {
    message.usage = {
      input_tokens: 1500,
      output_tokens: 1,
      cache_creation_input_tokens: 0,
      cache_read_input_tokens: 0,
    };
  }
  const delta: Record<string, unknown> = {
    type: "message_delta",
    delta: { stop_reason: "end_turn", stop_sequence: null },
  };
  if (usage) delta.usage = { output_tokens: 200 };
  return sse([
    { type: "message_start", message },
    { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
    { type: "content_block_delta", index: 0, delta: { type: "text_delta", text } },
    { type: "content_block_stop", index: 0 },
    delta,
    { type: "message_stop" },
  ]);
}

/** A verdict sized to the judge's message, in the rubric's exact JSON shape. */
function verdictFor(message: string) {
  const count = (tag: string) => (message.match(new RegExp(`<${tag} index=`, "g")) ?? []).length;
  return JSON.stringify({
    rubric: "v1",
    key_points: Array.from({ length: count("key_point") }, (_, index) => ({
      index,
      present: true,
    })),
    sentences: Array.from({ length: count("sentence") }, (_, index) => ({
      index,
      supported: true,
    })),
  });
}

/**
 * Anthropic's API on a fake fetch. Each role (answer or judge, told apart by the rubric's
 * system prompt) plays its own scripts for token counts and messages; the last step repeats.
 */
function anthropicNetwork(
  script: Partial<Record<`${Role}${"Count" | "Message"}`, readonly Step[]>> = {},
) {
  const calls = { answerCount: 0, judgeCount: 0, answerMessage: 0, judgeMessage: 0 };
  const seen: { role: Role; kind: string; key: string | null; body: Record<string, unknown> }[] =
    [];
  const fetchFn = vi.fn<typeof fetch>(async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const body = JSON.parse((init?.body as string) ?? "{}") as Record<string, unknown>;
    const role: Role = String(body.system ?? "").startsWith("You grade answers")
      ? "judge"
      : "answer";
    const kind = url.includes("/count_tokens") ? "Count" : "Message";
    const name = `${role}${kind}` as const;
    const n = ++calls[name];
    seen.push({ role, kind, key: new Headers(init?.headers).get("x-api-key"), body });
    const steps = script[name] ?? ["ok"];
    const step = steps[Math.min(n, steps.length) - 1]!;
    if (typeof step === "number") {
      return Response.json(
        { type: "error", error: { type: "api_error", message: `status ${step}` } },
        { status: step },
      );
    }
    if (kind === "Count") return Response.json({ input_tokens: 1500 });
    const messages = body.messages as { content: string }[];
    const text =
      role === "answer"
        ? ANSWER_UNITS
        : step === "malformed"
          ? "not json"
          : verdictFor(messages[0]!.content);
    return new Response(stream(String(body.model), text, step !== "no-usage"), {
      headers: { "content-type": "text/event-stream" },
    });
  });
  return { fetchFn, calls, seen };
}

/** Haiku 5.5 answers and a Sonnet 5.5 judge, each with its own key, both paid. */
async function setup(
  tag: string,
  network: ReturnType<typeof anthropicNetwork>,
  over: Partial<EvalDeps> & { judging?: boolean } = {},
) {
  const budgetName = `claude-${tag}`;
  if (!(await LedgerBudget.status(pool, budgetName)))
    await LedgerBudget.create(pool, budgetName, 1);
  const anthropic = (model: string, apiKey: string, maxTokens: number) =>
    createAnthropicChatModel({
      apiKey,
      model,
      fallbackModel: null,
      maxTokens,
      effort: "medium",
      timeoutMs: 5000,
      fetchFn: network.fetchFn,
    });
  const embed = createFakeEmbedder("fake-hash-v1");
  const { judging = true, ...rest } = over;
  const deps: EvalDeps = {
    pool,
    store: new EvalStore(pool),
    embedder: embed.embedder,
    embedPricing: FREE,
    chat: anthropic("claude-haiku-5-5", "answer-key", 4000),
    judge: judging
      ? { chat: anthropic("claude-sonnet-5-5", "judge-key", 8192), rubric: RUBRIC_V1 }
      : null,
    priceOf: pricingFor,
    budgetFor: () => stackBudgets([new SpendGuard(0.6), new LedgerBudget(pool, budgetName)]),
    retryBackoffMs: () => 0,
    stopOnStatus: [402, 429],
    providerTier: "paid",
    judgeProviderTier: "paid",
    answerProvider: "anthropic",
    judgeProvider: "anthropic",
    ...rest,
  };
  return { deps, embed, budgetName };
}

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 6 });
  const client = await pool.connect();
  try {
    const { rows } = await client.query<{ db: string }>("SELECT current_database() AS db");
    if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
    await client.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
    await runMigrations(client, path.resolve("db/migrations"));
    const report = await ingestPages({
      client,
      corpus: "test",
      baseUrl: FIXTURE_BASE_URL,
      pages: FIXTURE_PAGES.map(fixturePage),
      embedder: createFakeEmbedder("fake-hash-v1").embedder,
      pricing: FREE,
      guard: new SpendGuard(1),
    });
    if (report.stopped) throw new Error(report.stopped);
  } finally {
    client.release();
  }
});

beforeEach(async () => {
  await pool.query("TRUNCATE eval_runs, eval_answers, eval_judgments, quota_dispatches");
});

afterAll(async () => {
  await pool?.end();
});

describe("the Anthropic eval: providers, settings and provenance", () => {
  it("sends each role to its own model with its own key, and starts a fresh run beside Gemini's", async () => {
    // A Gemini-style run saved first: it must stay as it was.
    const geminiLike = createFakeChat(() => ({ text: ANSWER_TEXT }));
    const gemini = await setup("identity", anthropicNetwork(), {
      chat: {
        ...geminiLike.chat,
        model: "claude-opus-5-5",
        settings: { provider: "gemini-stand-in" },
      },
      judging: false,
      providerTier: "free",
    });
    const before = await runEval(plan(), gemini.deps);
    const geminiAnswers = await gemini.deps.store.answers(before.runs[0]!.runId);

    const network = anthropicNetwork();
    const run = await setup("identity", network, {
      maxGenerationCalls: 2,
      maxTokenCountCalls: 2,
    });
    const result = await runEval(plan(), run.deps);
    expect(result).toMatchObject({ stoppedBy: null, runs: [{ answered: 1, judged: 1 }] });
    expect(result.calls).toEqual({ generation: 2, tokenCount: 2 });
    expect(result.runs[0]!.runId).not.toBe(before.runs[0]!.runId);
    expect(result.runs[0]!.identity.answerModel.model).toBe("claude-haiku-5-5");
    expect(await gemini.deps.store.answers(before.runs[0]!.runId)).toEqual(geminiAnswers);

    const messages = network.seen.filter((s) => s.kind === "Message");
    expect(messages.map((m) => [m.role, m.body.model, m.key])).toEqual([
      ["answer", "claude-haiku-5-5", "answer-key"],
      ["judge", "claude-sonnet-5-5", "judge-key"],
    ]);
    for (const m of messages) {
      expect(m.body).toMatchObject({ output_config: { effort: "medium" }, stream: true });
      expect(m.body).not.toHaveProperty("temperature");
      expect(m.body).not.toHaveProperty("fallbacks"); // automatic fallbacks off
    }
    expect(messages[0]!.body.max_tokens).toBe(4000);
    expect(messages[1]!.body.max_tokens).toBe(8192);
    // The answer asks for the structured protocol's schema, on its count too; the judge's requests
    // are as they were.
    const format = { type: "json_schema", schema: ANSWER_UNITS_SCHEMA };
    expect(messages[0]!.body.output_config).toEqual({ effort: "medium", format });
    expect(messages[1]!.body.output_config).toEqual({ effort: "medium" });
    const counts = network.seen.filter((s) => s.kind === "Count");
    expect(counts.map((c) => [c.role, c.body.output_config ?? null])).toEqual([
      ["answer", { format }],
      ["judge", null],
    ]);
    expect(result.runs[0]!.identity.protocol).toBe(protocolIdentity(UNITS_PROTOCOL));
    expect(before.runs[0]!.identity).not.toHaveProperty("protocol");

    const answer = (await run.deps.store.answers(result.runs[0]!.runId)).get("a1")!;
    expect(answer).toMatchObject({ status: "done", provider: "anthropic", providerTier: "paid" });
    expect(answer.outcome!.model.servedBy).toBe("claude-haiku-5-5");
    // The provider's JSON is kept apart from the rendered text that was checked and served.
    expect(answer.outcome!.structured).toEqual({
      protocol: "answer-units-1",
      providerText: ANSWER_UNITS,
      problems: [],
    });
    expect(answer.outcome!.text).toBe("- Use CREATE INDEX with the CONCURRENTLY option [S1].");
    // 1,500 input and 200 output tokens at Haiku's $0.10 / $0.50 per million.
    expect(answer.outcome!.costUsd.answer).toBeCloseTo(0.00025, 9);
    const { rows } = await pool.query<{ result: Record<string, unknown> }>(
      "SELECT result FROM eval_judgments WHERE run_id = $1",
      [result.runs[0]!.runId],
    );
    expect(rows[0]!.result).toMatchObject({
      status: "done",
      provider: "anthropic",
      providerTier: "paid",
    });
    // 1,500 input and 200 output tokens at Sonnet's $2 / $10 per million.
    expect(rows[0]!.result.costUsd).toBeCloseTo(0.005, 9);
  });
});

describe("the shared ceilings, through the Anthropic adapter", () => {
  const ceilings = (gen: number, count = gen) => ({
    maxGenerationCalls: gen,
    maxTokenCountCalls: count,
  });

  it("limits 1/1 allow one token count and one answer", async () => {
    const network = anthropicNetwork();
    const run = await setup("pair-1", network, { judging: false, ...ceilings(1) });
    const result = await runEval(plan(), run.deps);
    expect(result).toMatchObject({ stoppedBy: null, runs: [{ answered: 1 }] });
    expect(network.calls).toMatchObject({ answerCount: 1, answerMessage: 1 });
  });

  it("limits 12/12 allow six answers and their six verdicts", async () => {
    const network = anthropicNetwork();
    const run = await setup("pair-12", network, ceilings(12));
    const result = await runEval(plan(6), run.deps);
    expect(result).toMatchObject({ stoppedBy: null, runs: [{ answered: 6, judged: 6 }] });
    expect(result.calls).toEqual({ generation: 12, tokenCount: 12 });
    expect(network.calls).toEqual({
      answerCount: 6,
      judgeCount: 6,
      answerMessage: 6,
      judgeMessage: 6,
    });
    // The run's aggregate call summary (no per-item verdicts in it).
    const summary = await runCallSummary(
      run.deps.store,
      result.runs[0]!.runId,
      judgeId(run.deps.judge!),
    );
    expect(summary.answers).toMatchObject({
      done: 6,
      answered: 6,
      refused: 0,
      errors: 0,
      generationAttempts: 6,
      inputTokens: 9000,
      outputTokens: 1200,
      latency: { n: 6 },
    });
    expect(summary.answers.listPriceUsd).toBeCloseTo(6 * 0.00025, 9);
    expect(summary.verdicts).toMatchObject({
      done: 6,
      errors: 0,
      withMetadata: 6,
      withoutMetadata: 0,
      generationAttempts: 6,
      tokenCountAttempts: 6,
      parseAttempts: 6,
      inputTokens: 9000,
      outputTokens: 1200,
      latency: { n: 6 },
    });
    expect(summary.verdicts.listPriceUsd).toBeCloseTo(6 * 0.005, 9);
  });

  it("counts provider retries and malformed-verdict retries, and refuses the attempt past the ceiling", async () => {
    // Unbounded, this verdict would be 529, malformed, then a second parse attempt.
    const network = anthropicNetwork({ judgeMessage: [529, "malformed", 529, "malformed"] });
    const run = await setup("nested", network, ceilings(4));
    const result = await runEval(plan(), run.deps);
    expect(network.calls.answerMessage).toBe(1);
    expect(network.calls.judgeMessage).toBe(3); // 1 + 3 = the ceiling; the fourth is refused
    expect(result.stoppedBy).toMatch(/ceiling of 4 generation call/);
    const ledger = await LedgerBudget.status(pool, run.budgetName);
    expect(ledger).toMatchObject({ reservedUsd: 0, openReservations: 0, stoppedReason: null });
  });

  it("counts verdicts of answers saved earlier, which --max-items doesn't limit", async () => {
    const first = await setup("backlog", anthropicNetwork(), { judging: false });
    await runEval(plan(2), first.deps);
    const network = anthropicNetwork();
    const run = await setup("backlog", network, { maxAnswerItems: 1, ...ceilings(1) });
    const result = await runEval(plan(2), run.deps);
    expect(network.calls).toMatchObject({ answerMessage: 0, judgeMessage: 1 });
    expect(result.stoppedBy).toMatch(/ceiling of 1 generation call/);
  });

  it("lets a counted request retry at the token-count ceiling, then refuses new work before its embedding", async () => {
    const network = anthropicNetwork({ answerMessage: [529, "ok"] });
    const run = await setup("count-edge", network, { judging: false, ...ceilings(3, 1) });
    const result = await runEval(plan(2), run.deps);
    expect(network.calls).toMatchObject({ answerCount: 1, answerMessage: 2 });
    expect(run.embed.stats.calls).toBe(1);
    expect(result.stoppedBy).toMatch(/ceiling of 1 token-count call/);
  });
});

describe("the paid 402/429 stop, through the Anthropic adapter", () => {
  const none = { answerCount: 0, judgeCount: 0, answerMessage: 0, judgeMessage: 0 };
  it.each([
    ["a token count's 429", { answerCount: [429] }, { ...none, answerCount: 1 }],
    ["an answer's 429", { answerMessage: [429] }, { ...none, answerCount: 1, answerMessage: 1 }],
    [
      "a verdict's 402",
      { judgeMessage: [402] },
      { answerCount: 1, judgeCount: 1, answerMessage: 1, judgeMessage: 1 },
    ],
  ] as const)("ends the run on %s, before any other call", async (_, script, expected) => {
    const network = anthropicNetwork(script);
    const run = await setup(`stop-${Object.keys(script)[0]}`, network);
    const result = await runEval(plan(3), run.deps);
    expect(network.calls).toEqual(expected); // no retry, and nothing after it
    expect(result.stoppedBy).toMatch(/(402|429), which ends this run/);
    expect(run.embed.stats.calls).toBe(1); // a2 and a3 never started
  });
});

describe("unknown costs and cancellation, through the Anthropic adapter", () => {
  it("stops every budget when a response's usage is missing, and saves nothing for the item", async () => {
    const network = anthropicNetwork({ answerMessage: ["no-usage"] });
    const run = await setup("unknown-cost", network);
    const result = await runEval(plan(3), run.deps);
    expect(result.stoppedBy).toMatch(/accounting_error|Can't account/);
    expect(network.calls.answerMessage).toBe(1);
    const ledger = await LedgerBudget.status(pool, run.budgetName);
    expect(ledger!.stoppedReason).not.toBeNull();
    expect((await run.deps.store.answers(result.runs[0]!.runId)).has("a1")).toBe(false);
  });

  it("sends and reserves nothing when cancelled first, and counts a cancelled sent attempt in full", async () => {
    const haiku = (fetchFn: typeof fetch) =>
      createAnthropicChatModel({
        apiKey: "answer-key",
        model: "claude-haiku-5-5",
        fallbackModel: null,
        maxTokens: 4000,
        effort: "medium",
        timeoutMs: 5000,
        fetchFn,
      });
    const request = { system: "s", userMessage: "u" };

    const network = anthropicNetwork();
    const early = new AbortController();
    early.abort();
    const before = new SpendGuard(1);
    await expect(
      budgetedChatCall(
        haiku(network.fetchFn),
        { ...request, signal: early.signal },
        {
          budget: before,
          priceOf: pricingFor,
          label: "answer",
          signal: early.signal,
        },
      ),
    ).rejects.toThrow();
    expect(network.fetchFn).not.toHaveBeenCalled();
    expect(before.reservedUsd + before.spentUsd).toBe(0);

    // Counted, then cancelled while the answer is in flight: it may have been billed.
    const late = new AbortController();
    const hanging = vi.fn<typeof fetch>(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/count_tokens")) return Response.json({ input_tokens: 1500 });
      setTimeout(() => late.abort(), 5);
      return new Promise<Response>((_, reject) =>
        init!.signal!.addEventListener("abort", () => reject(init!.signal!.reason), { once: true }),
      );
    });
    const guard = new SpendGuard(1);
    await expect(
      budgetedChatCall(
        haiku(hanging),
        { ...request, signal: late.signal },
        {
          budget: guard,
          priceOf: pricingFor,
          label: "answer",
          signal: late.signal,
        },
      ),
    ).rejects.toThrow();
    // (1,500 × 1.02 + 50) input + 4,000 output at Haiku's rates: the full reservation.
    expect(guard.spentUsd).toBeCloseTo((1580 * 0.1 + 4000 * 0.5) / 1_000_000, 6);
    expect(guard.reservedUsd).toBe(0);
  });
});

describe("judge call metadata, through the Anthropic adapter", () => {
  const verdictRecords = async (runId: string) =>
    (
      await pool.query<{ item_id: string; status: string; result: JudgmentRecord }>(
        "SELECT item_id, status, result FROM eval_judgments WHERE run_id = $1 ORDER BY item_id",
        [runId],
      )
    ).rows;

  it("saves each verdict's provider usage, calls sent, parse attempts and timings", async () => {
    const network = anthropicNetwork({ judgeMessage: [529, "ok"] });
    const run = await setup("meta-done", network);
    const result = await runEval(plan(), run.deps);
    const [row] = await verdictRecords(result.runs[0]!.runId);
    expect(row!.result).toMatchObject({
      status: "done",
      attempts: 1, // one reply parsed
      generationAttempts: 2, // the 529 and its retry
      tokenCountAttempts: 1,
      usage: [
        expect.objectContaining({
          model: "claude-sonnet-5-5",
          inputTokens: 1500,
          outputTokens: 200,
        }),
      ],
    });
    // 1,500 input and 200 output tokens at Sonnet's $2 / $10 per million; the 529 counted in full.
    expect(row!.result.costUsd).toBeCloseTo(0.005, 9);
    expect(row!.result.countedUsd).toBeGreaterThan(row!.result.costUsd!);
    expect(Object.keys(row!.result.timings!).sort()).toEqual([
      "countMs",
      "generationMs",
      "totalMs",
    ]); // jsonb reorders keys
  });

  it("saves what a failed verdict's calls used on its error record", async () => {
    const network = anthropicNetwork({ judgeMessage: ["malformed"] });
    const run = await setup("meta-error", network);
    const result = await runEval(plan(), run.deps);
    const [row] = await verdictRecords(result.runs[0]!.runId);
    expect(row).toMatchObject({ status: "error" });
    expect(row!.result).toMatchObject({
      error: expect.stringMatching(/unusable twice/),
      attempts: 2,
      generationAttempts: 2,
      tokenCountAttempts: 2,
      usage: [expect.anything(), expect.anything()],
    });
  });

  it("keeps a record made before the metadata existed readable, with its metadata unknown", async () => {
    const run = await setup("meta-old", anthropicNetwork(), { judging: false });
    const result = await runEval(plan(), run.deps);
    const runId = result.runs[0]!.runId;
    await run.deps.store.saveJudgment(runId, "a1", "an-earlier-judge", {
      status: "done",
      inputHash: "h",
      costUsd: 0.0037,
      countedUsd: 0.0037,
      attempts: 1,
    });
    const [stored] = (await run.deps.store.judgments(runId, "an-earlier-judge")).get("a1")!;
    expect(judgmentCallMetadata(stored!)).toMatchObject({
      known: false,
      usage: null,
      generationAttempts: null,
      timings: null,
      parseAttempts: 1,
      costUsd: 0.0037,
    });
  });
});
