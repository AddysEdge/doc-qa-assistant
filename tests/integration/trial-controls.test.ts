// The paid trial's controls, with fake models on the test database:
// 1. one generation-call ceiling per invocation, shared by answers and verdicts and counting every
//    dispatched attempt (provider retries, malformed-verdict retries, verdicts of saved answers);
// 2. on the paid tier the first 402 or 429 ends the invocation before any other provider call;
// 3. unverified paid limits stop every entry point before any provider work.
// The new controls are passed as plain options and errors are matched by name, so this file also
// runs against code without them (and fails there, which is the point of a regression test).
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { answerQuestion } from "../../src/lib/answer/answer";
import { handleAsk } from "../../src/lib/api/ask";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { pricingFor } from "../../src/lib/cost/pricing";
import {
  QuotaTracker,
  withProviderQuota,
  withQuota,
  type QuotaGroup,
} from "../../src/lib/cost/quota";
import { SpendGuard, stackBudgets } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { buildLock, type EvalItem } from "../../src/lib/eval/dataset";
import { CONFIGS } from "../../src/lib/eval/experiments";
import { judgeAnswer, RUBRIC_V1 } from "../../src/lib/eval/judge";
import { runEval, type EvalDeps } from "../../src/lib/eval/runner";
import { EvalStore } from "../../src/lib/eval/store";
import { ingestPages } from "../../src/lib/ingest/ingest";
import type { ChatRequest, ChatResult } from "../../src/lib/llm/chat";
import { ProviderError } from "../../src/lib/llm/errors";
import { readSse, type SseMessage } from "../../src/lib/sse";
import { makeItem } from "../helpers/eval-items";
import { createFakeChat } from "../helpers/fake-chat";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
const PAID_STOP = [402, 429];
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
];
const lock = buildLock(items, ["a1"], "seed", new Date("2026-10-20T00:00:00Z"), []);
const config = { ...CONFIGS.baseline!, corpus: "test" };
const plan = { items, fixtures: [], lock, config, repetitions: [1] };

const verified = (name: string): QuotaGroup => ({
  name,
  tier: "free",
  limits: {
    perDay: 1000,
    perMinute: 1000,
    tier: "free",
    project: "test",
    checkedOn: "2026-10-22",
    source: "test",
  },
});

type Step = Partial<ChatResult> | Error;
/** A fake model that plays `steps` in order (the last one repeats); an Error step is thrown. */
function scripted(steps: Step[], countError?: Error) {
  const fake = createFakeChat((_request: ChatRequest, call: number) => {
    const step = steps[Math.min(call, steps.length) - 1]!;
    if (step instanceof Error) throw step;
    return step;
  });
  if (countError) {
    fake.chat = {
      ...fake.chat,
      async countInputTokens() {
        fake.stats.counts++;
        throw countError;
      },
    };
  }
  return fake;
}

const ANSWER: Step = { text: "Use CREATE INDEX with the CONCURRENTLY option [S1]." };
/** A verdict in the exact shape the judge must return, sized to the message it was given. */
const verdictFor = (request: ChatRequest): Partial<ChatResult> => {
  const count = (tag: string) =>
    (request.userMessage.match(new RegExp(`<${tag} index=`, "g")) ?? []).length;
  return {
    text: JSON.stringify({
      rubric: "v1",
      key_points: Array.from({ length: count("key_point") }, (_, index) => ({
        index,
        present: true,
      })),
      sentences: Array.from({ length: count("sentence") }, (_, index) => ({
        index,
        supported: true,
      })),
    }),
  };
};
const goodJudge = () => createFakeChat((request) => verdictFor(request));
const MALFORMED: Step = { text: "not json" };
const status = (code: number) =>
  new ProviderError(`Gemini returned ${code}`, code, code === 429 || code >= 500);
/** Each verdict attempt: two 503s, then a malformed reply on the provider's last retry. */
const NESTED: Step[] = [status(503), status(503), MALFORMED, status(503), status(503), MALFORMED];

/** Everything one invocation needs; the controls under test go in `over`. */
async function setup(
  tag: string,
  models: {
    answer?: ReturnType<typeof createFakeChat>;
    judge?: ReturnType<typeof createFakeChat> | null;
  },
  over: Record<string, unknown> = {},
) {
  const answer = models.answer ?? scripted([ANSWER]);
  const judge = models.judge === undefined ? goodJudge() : models.judge;
  const embed = createFakeEmbedder("fake-hash-v1");
  const budgetName = `trial-${tag}`;
  if (!(await LedgerBudget.status(pool, budgetName)))
    await LedgerBudget.create(pool, budgetName, 10);
  const deps = {
    pool,
    store: new EvalStore(pool),
    embedder: embed.embedder,
    embedPricing: FREE,
    chat: withQuota(answer.chat, new QuotaTracker(pool, verified(`answer-${tag}`))),
    judge: judge
      ? {
          chat: withQuota(judge.chat, new QuotaTracker(pool, verified(`judge-${tag}`))),
          rubric: RUBRIC_V1,
        }
      : null,
    priceOf: pricingFor,
    budgetFor: () => stackBudgets([new SpendGuard(0.6), new LedgerBudget(pool, budgetName)]),
    retryBackoffMs: () => 0,
    ...over,
  } as EvalDeps;
  return { deps, answer, judge, embed, budgetName };
}

const quotaUsed = async (group: string) =>
  (
    await pool.query<{ n: number }>(
      "SELECT count(*)::int AS n FROM quota_dispatches WHERE quota_group = $1",
      [group],
    )
  ).rows[0]!.n;

/** The ledger row's open reservations, and how many attempts it counted per label. */
async function ledger(budget: string) {
  const status = await LedgerBudget.status(pool, budget);
  const { rows } = await pool.query<{ label: string; status: string; n: number }>(
    `SELECT label, status, count(*)::int AS n FROM spend_events WHERE budget = $1
      GROUP BY 1, 2 ORDER BY 1, 2`,
    [budget],
  );
  return { reservedUsd: status!.reservedUsd, spentUsd: status!.spentUsd, events: rows };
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
  await pool.query(
    "TRUNCATE eval_runs, eval_answers, eval_judgments, quota_dispatches, quota_adjustments",
  );
});

afterAll(async () => {
  await pool?.end();
});

describe("1. one generation-call ceiling per invocation", () => {
  it("counts verdicts of answers saved earlier, which --max-items doesn't limit", async () => {
    // Earlier invocation: three answers saved, none judged.
    const earlier = await setup("backlog", { judge: null });
    await runEval(plan, earlier.deps);
    expect(earlier.answer.stats.generates).toBe(3);

    const now = await setup("backlog", {}, { maxAnswerItems: 1, maxGenerationCalls: 2 });
    const { stoppedBy } = await runEval(plan, now.deps);
    expect(now.answer.stats.generates).toBe(0); // nothing new to answer
    expect(now.judge!.stats.generates).toBe(2); // the third saved answer's verdict waits
    expect(stoppedBy).toMatch(/ceiling of 2 generation call/);
  });

  it("is shared by answers and verdicts", async () => {
    const run = await setup("shared", {}, { maxGenerationCalls: 3 });
    const { stoppedBy } = await runEval(plan, run.deps);
    // a1 answered and judged, a2 answered; a2's verdict would be the fourth call.
    expect(run.answer.stats.generates + run.judge!.stats.generates).toBe(3);
    expect(stoppedBy).toMatch(/ceiling of 3 generation call/);
  });

  it("counts provider retries and malformed-verdict retries inside one verdict", async () => {
    // Unbounded, one verdict takes 6 generation calls: two parse attempts, each two 503s and
    // then a malformed reply.
    const unbounded = await setup("nested-free", { judge: scripted(NESTED) });
    await runEval({ ...plan, items: [items[0]!] }, unbounded.deps);
    expect(unbounded.judge!.stats.generates).toBe(6);
    await pool.query("TRUNCATE eval_runs, eval_answers, eval_judgments");

    const judge = scripted(NESTED);
    const run = await setup("nested", { judge }, { maxGenerationCalls: 4 });
    const { stoppedBy } = await runEval({ ...plan, items: [items[0]!] }, run.deps);
    expect(run.answer.stats.generates).toBe(1);
    expect(run.judge!.stats.generates).toBe(3); // 1 answer + 3 judge attempts = the ceiling of 4
    expect(stoppedBy).toMatch(/ceiling of 4 generation call/);
  });

  it("sends nothing past the ceiling: no quota, no spending, no open reservation, leases free", async () => {
    const run = await setup("blocked", { judge: scripted(NESTED) }, { maxGenerationCalls: 4 });
    await runEval({ ...plan, items: [items[0]!] }, run.deps);
    // Only dispatched attempts used quota: the blocked fourth judge attempt didn't.
    expect(await quotaUsed("answer-blocked")).toBe(1);
    expect(await quotaUsed("judge-blocked")).toBe(3);
    const after = await ledger(run.budgetName);
    expect(after.reservedUsd).toBe(0);
    expect(after.events.filter((e) => e.status === "reserved")).toEqual([]);
    expect(
      after.events.filter((e) => e.label.startsWith("judge")).reduce((n, e) => n + e.n, 0),
    ).toBe(3);
    // The checkpoint is kept and the verdict's lease was released: the next invocation judges it.
    const next = await setup("blocked", {});
    const { stoppedBy } = await runEval({ ...plan, items: [items[0]!] }, next.deps);
    expect(stoppedBy).toBeNull();
    expect(next.answer.stats.generates).toBe(0);
    expect(next.judge!.stats.generates).toBe(1);
  });
});

describe("2. on the paid tier, the first 402 or 429 ends the invocation", () => {
  it("stops on an answer's 429 without retrying it or calling anything else", async () => {
    const answer = scripted([status(429), ANSWER]);
    const run = await setup("answer-429", { answer }, { stopOnStatus: PAID_STOP });
    const { stoppedBy, runs } = await runEval(plan, run.deps);
    expect(answer.stats.generates).toBe(1); // no retry
    expect(answer.stats.counts).toBe(1);
    expect(run.embed.stats.calls).toBe(1); // a2 and a3 were never started
    expect(run.judge!.stats.generates + run.judge!.stats.counts).toBe(0);
    expect(stoppedBy).toMatch(/429/);
    // The sent request keeps its accounting: one quota entry, counted at its full reservation.
    expect(await quotaUsed("answer-answer-429")).toBe(1);
    const spent = await ledger(run.budgetName);
    expect(spent.reservedUsd).toBe(0);
    expect(spent.spentUsd).toBeGreaterThan(0);
    const saved = await run.deps.store.answers(runs[0]!.runId);
    expect(saved.get("a1")).toMatchObject({ status: "error" });
    expect(saved.has("a2")).toBe(false);
  });

  it("stops on a verdict's 402, before the next item is answered", async () => {
    const judge = scripted([status(402)]);
    const run = await setup("judge-402", { judge }, { stopOnStatus: PAID_STOP });
    const { stoppedBy } = await runEval(plan, run.deps);
    expect(run.answer.stats.generates).toBe(1); // a1 only
    expect(judge.stats.generates).toBe(1);
    expect(stoppedBy).toMatch(/402/);
  });

  it("stops on a token count's 429: no retry, and no generation call", async () => {
    const answer = scripted([ANSWER], status(429));
    const run = await setup("count-429", { answer }, { stopOnStatus: PAID_STOP });
    const { stoppedBy } = await runEval(plan, run.deps);
    expect(answer.stats.counts).toBe(1);
    expect(answer.stats.generates).toBe(0);
    expect(run.embed.stats.calls).toBe(1);
    expect(stoppedBy).toMatch(/429/);
    expect(await quotaUsed("answer-count-429")).toBe(0);
  });

  it("keeps the free tier's retries: a 429 is retried and the run goes on", async () => {
    const answer = scripted([status(429), ANSWER]);
    const run = await setup("free-429", { answer });
    const { stoppedBy, runs } = await runEval(plan, run.deps);
    expect(stoppedBy).toBeNull();
    expect(runs[0]).toMatchObject({ answered: 3, errors: 0 });
    expect(answer.stats.generates).toBe(4); // a1 twice (the retry), a2, a3
  });
});

describe("1b. both ceilings together: a counted request may still generate", () => {
  /** Six answerable items: with their verdicts, twelve count-and-generate pairs. */
  const six = [
    ...items,
    makeItem({
      id: "a4",
      split: "dev",
      question: "How is an index built without blocking writes?",
    }),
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
  const sixPlan = {
    ...plan,
    items: six,
    lock: buildLock(six, ["a1"], "seed", new Date("2026-10-20T00:00:00Z"), []),
  };
  const ceilings = (n: number, counts = n) => ({
    maxGenerationCalls: n,
    maxTokenCountCalls: counts,
  });

  it("limits 1/1 allow one token count and one generation call", async () => {
    const run = await setup("pair-1", { judge: null }, ceilings(1));
    const result = await runEval({ ...plan, items: [items[0]!] }, run.deps);
    expect(run.answer.stats).toMatchObject({ counts: 1, generates: 1 });
    expect(result).toMatchObject({ stoppedBy: null, runs: [{ answered: 1, errors: 0 }] });
    expect(result.calls).toEqual({ generation: 1, tokenCount: 1 });
  });

  it("limits 2/2 allow two complete count-and-generate pairs", async () => {
    const run = await setup("pair-2", {}, ceilings(2));
    const result = await runEval({ ...plan, items: [items[0]!] }, run.deps);
    expect(run.answer.stats).toMatchObject({ counts: 1, generates: 1 });
    expect(run.judge!.stats).toMatchObject({ counts: 1, generates: 1 });
    expect(result).toMatchObject({ stoppedBy: null, runs: [{ answered: 1, judged: 1 }] });
  });

  it("the CLI's 12/12 permits its twelfth counted generation", async () => {
    const run = await setup("pair-12", {}, ceilings(12));
    const result = await runEval(sixPlan, run.deps);
    expect(run.answer.stats.generates + run.judge!.stats.generates).toBe(12);
    expect(run.answer.stats.counts + run.judge!.stats.counts).toBe(12);
    expect(result).toMatchObject({ stoppedBy: null, runs: [{ answered: 6, judged: 6 }] });
    expect(result.calls).toEqual({ generation: 12, tokenCount: 12 });
  });

  it("lets retries reuse a token count, then stops before new work's query embedding", async () => {
    const answer = scripted([status(503), ANSWER]);
    // Generation capacity remains (3): the token-count ceiling (1) is what ends the run.
    const run = await setup("retry-reuse", { answer, judge: null }, ceilings(3, 1));
    const result = await runEval({ ...plan, items: items.slice(0, 2) }, run.deps);
    expect(answer.stats).toMatchObject({ counts: 1, generates: 2 }); // one count, a retry
    expect(result.runs[0]).toMatchObject({ answered: 1 });
    // a2 would need a second token count: refused before its query was embedded.
    expect(run.embed.stats.calls).toBe(1);
    expect(result.stoppedBy).toMatch(/ceiling of 1 token-count call/);
    expect(result.calls).toEqual({ generation: 2, tokenCount: 1 });
  });

  it("refuses further calls without quota use or spending, keeping the checkpoint", async () => {
    // One count, one generation: the 503's retry is refused at the generation ceiling.
    const answer = scripted([status(503), ANSWER]);
    const run = await setup("refused", { answer, judge: null }, ceilings(1));
    const result = await runEval({ ...plan, items: [items[0]!] }, run.deps);
    expect(answer.stats).toMatchObject({ counts: 1, generates: 1 });
    expect(result.stoppedBy).toMatch(/ceiling of 1 generation call/);
    expect(await quotaUsed("answer-refused")).toBe(1); // the sent attempt only
    const spent = await ledger(run.budgetName);
    expect(spent.reservedUsd).toBe(0);
    expect(spent.events).toEqual([
      { label: "answer", status: "settled", n: 1 },
      { label: "count answer input tokens", status: "settled", n: 1 },
      { label: "embed query", status: "settled", n: 1 },
    ]);
    // Nothing was saved for a1, and its lease is free: the next invocation answers it.
    expect((await run.deps.store.answers(result.runs[0]!.runId)).has("a1")).toBe(false);
    const next = await setup("refused", { judge: null }, ceilings(1));
    expect(await runEval({ ...plan, items: [items[0]!] }, next.deps)).toMatchObject({
      stoppedBy: null,
      runs: [{ answered: 1 }],
    });
  });
});

describe("3. unverified paid limits stop every entry point before provider work", () => {
  const paidUnverified = () => {
    const fake = createFakeChat(() => ANSWER as Partial<ChatResult>);
    return { fake, chat: withProviderQuota(fake.chat, "gemini", pool, "paid") };
  };

  it("answering (the web, the live checks, the eval): no embedding, no token count", async () => {
    const { fake, chat } = paidUnverified();
    const embed = createFakeEmbedder("fake-hash-v1");
    const client = await pool.connect();
    const error = await answerQuestion(items[0]!.question, {
      client,
      embedder: embed.embedder,
      embedPricing: FREE,
      chat,
      priceOf: pricingFor,
      budget: new SpendGuard(1),
      corpus: "test",
      k: 8,
    })
      .catch((e) => e)
      .finally(() => client.release());
    expect(error).toMatchObject({ name: "QuotaUnverifiedError", tier: "paid" });
    expect(embed.stats.calls).toBe(0);
    expect(fake.stats.counts + fake.stats.generates).toBe(0);
  });

  it("the web route answers quota_unverified without touching a provider", async () => {
    const { fake, chat } = paidUnverified();
    const embed = createFakeEmbedder("fake-hash-v1");
    const response = await handleAsk(
      new Request("http://localhost/api/ask", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ question: items[0]!.question }),
      }),
      () => ({
        deadlineMs: 60_000,
        async run(question, { signal, onProgress }) {
          const client = await pool.connect();
          try {
            return await answerQuestion(
              question,
              {
                client,
                embedder: embed.embedder,
                embedPricing: FREE,
                chat,
                priceOf: pricingFor,
                budget: new SpendGuard(1),
                corpus: "test",
                k: 8,
              },
              { signal, onProgress },
            );
          } finally {
            client.release();
          }
        },
      }),
      { log: () => {} },
    );
    const events: SseMessage[] = [];
    for await (const m of readSse(response.body!)) events.push(m);
    expect(events.find((e) => e.event === "error")?.data).toMatchObject({
      code: "quota_unverified",
    });
    expect(events.some((e) => e.event === "sources")).toBe(false);
    expect(embed.stats.calls + fake.stats.counts + fake.stats.generates).toBe(0);
  });

  it("judging: no token count before the unverified quota is found", async () => {
    const { fake, chat } = paidUnverified();
    const error = await judgeAnswer(
      { question: "Q?", keyPoints: ["K"], sentences: [{ text: "T [S1].", passages: [] }] },
      { judge: { chat, rubric: RUBRIC_V1 }, budget: new SpendGuard(1), priceOf: pricingFor },
    ).catch((e) => e);
    expect(error).toMatchObject({ name: "QuotaUnverifiedError", tier: "paid" });
    expect(fake.stats.counts + fake.stats.generates).toBe(0);
  });
});
