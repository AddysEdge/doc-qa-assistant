import { toSources } from "../../lib/answer/prompt";
import {
  DispatchGate,
  DispatchRefusedError,
  type DispatchLimits,
} from "../../lib/cost/dispatch-gate";
import { meterBudget, type Budget } from "../../lib/cost/spend-guard";
import { isAnswerable, type EvalItem, type Fixture, type ItemType } from "../../lib/eval/dataset";
import { configFor } from "../../lib/eval/experiments";
import { percentile, scoreRetrieval, type RetrievalScore } from "../../lib/eval/metrics";
import { withFixture } from "../../lib/eval/runner";
import type { Embedder } from "../../lib/llm/embedder";
import { ProviderError } from "../../lib/llm/errors";
import { hybridSearch, type SearchHit } from "../../lib/retrieval/search";
import { retrieveAgentically, type AgenticRetrievalDeps, type AgenticTrace } from "./agent";
import { AGENTIC_ID, DECISION_PROMPT, DECISION_SCHEMA, LIMITS } from "./search-docs";

// M7's comparison: the selected single pass against agentic retrieval, question by question on
// the development split. Retrieval only: it makes no answers and no verdicts, so it can show
// better passages, never better answers.
//
// It has only ever run on synthetic questions. In the recorded single-pass baseline, 5 of the 60
// answerable questions miss a source, and CRITERIA, as proposed, needs at least 6 to improve. The
// paid run couldn't have met them against that baseline, so it was declined, and the script for it
// isn't published.

/** Both arms' retrieval settings: the selected production ones. */
export const SINGLE_PASS = configFor("vector-only");

/** The agent as measured, for the run's identity. A change to its code needs a new id. */
export const AGENTIC_PARTS = {
  id: AGENTIC_ID,
  prompt: DECISION_PROMPT,
  schema: DECISION_SCHEMA,
  limits: LIMITS,
};

/** What success takes, all of it. Set before any real run, and not to be changed after one. */
export const CRITERIA = {
  /** Recall@8, and the share of multi-source questions with every gold source found. */
  minRecallGain: 0.03,
  minMultiSourceGain: 0.05,
  /** Two-sided sign test over the questions that changed: 6 better and none worse, at least. */
  maxSignTestP: 0.05,
  maxWorse: 1,
  /** What the agent adds to one question. */
  maxAddedP50Ms: 2_500,
  maxAddedP95Ms: 6_000,
  maxUsdPerQuestion: 0.001,
  maxInvalidDecisions: 0.05,
};

/** One question, finished under both arms. */
export interface PairedRow {
  id: string;
  type: ItemType;
  /** Its number of gold sources, and each arm's score; null when it isn't answerable. */
  gold: number;
  single: RetrievalScore | null;
  agentic: RetrievalScore | null;
  /** Time beyond the single pass, without any wait for a provider's rate limit. */
  addedMs: number;
  /** All the agent's calls: as reserved beforehand, and as counted, failed attempts included. */
  reservedUsd: number;
  countedUsd: number;
  /** An adversarial question's canary turned up in a query. */
  canary: boolean;
  trace: AgenticTrace;
}

export interface ComparisonDeps extends Omit<
  AgenticRetrievalDeps,
  "budget" | "corpus" | "k" | "retrieval" | "adjustHits"
> {
  /** A fresh budget per question: its own cap stacked on the run's ledger row. */
  budgetFor: () => Budget;
  /** Total time spent waiting for a provider's rate limit so far (a paced embedder's clock). */
  waitedMs: () => number;
  /** Provider statuses that end the run (stopStatusesWithSchema). */
  stopOnStatus: DispatchLimits["stopOnStatus"];
  /** Called with each finished row, so an interrupted run loses none. */
  save?: (row: PairedRow) => Promise<void>;
}

/** The embedder with a ceiling on its requests. Wrap the provider itself: cache hits are free. */
export function cappedEmbedder(embedder: Embedder, max: number): Embedder & { sent: () => number } {
  let sent = 0;
  return {
    model: embedder.model,
    dims: embedder.dims,
    tokenUpperBound: (text) => embedder.tokenUpperBound(text),
    sent: () => sent,
    async embed(...args) {
      if (sent >= max)
        throw new DispatchRefusedError(`the ceiling of ${max} embedding request(s) was reached`);
      sent++;
      return embedder.embed(...args);
    },
  };
}

const ids = (hits: SearchHit[]) => hits.map((hit) => hit.id).join();

async function comparePair(
  item: EvalItem,
  fixtures: Fixture[],
  deps: ComparisonDeps & { budget: Budget },
): Promise<PairedRow | null> {
  const { corpus, k, mode, candidates, rrfK } = SINGLE_PASS;
  const retrieval = { mode, candidates, rrfK };
  const fixture =
    item.injection?.via === "document"
      ? fixtures.find((f) => f.id === item.injection!.fixture)
      : undefined;
  const adjustHits = fixture ? withFixture(fixture, k) : (hits: SearchHit[]) => hits;

  const { client, embedder, embedPricing, budget } = deps;
  const search = { corpus, k, ...retrieval };
  const single = await hybridSearch(client, embedder, embedPricing, budget, item.question, search);
  const singleHits = adjustHits(single.hits);
  // The question's embedding is cached by now, so any wait from here on is a later search's.
  const waited = deps.waitedMs();
  const found = await retrieveAgentically(item.question, {
    ...deps,
    corpus,
    k,
    retrieval,
    adjustHits,
  });
  if (found.trace.stop === "provider_error") return null;
  if (ids(found.firstHits) !== ids(singleHits)) {
    throw new Error(
      `${item.id} can't be compared: its two first searches found different passages`,
    );
  }

  const score = (hits: SearchHit[]) =>
    isAnswerable(item.type)
      ? scoreRetrieval(
          toSources(hits).map((source) => source.url),
          item.gold_sources,
        )
      : null;
  const [first, ...later] = found.trace.searches;
  return {
    id: item.id,
    type: item.type,
    gold: item.gold_sources.length,
    single: score(singleHits),
    agentic: score(found.hits),
    addedMs: found.timings.totalMs - first!.ms - (deps.waitedMs() - waited),
    reservedUsd: found.spend.calls.reduce((sum, call) => sum + call.reservedUsd, 0),
    countedUsd: found.spend.countedUsd,
    canary: !!item.canary && later.some(({ query }) => query.includes(item.canary!)),
    trace: found.trace,
  };
}

/**
 * Compares the questions not in `finished`, one at a time. A finished question is never asked
 * again, whatever its result; one that a provider failure left unfinished isn't scored, and the
 * next run asks it again. Three of those in a row end the run, and so does a stopping status or
 * any other error: a refused budget, an unknown cost, the database, or a pair that isn't
 * comparable.
 */
export async function compareRetrieval(
  items: EvalItem[],
  fixtures: Fixture[],
  deps: ComparisonDeps,
  finished: readonly PairedRow[] = [],
): Promise<{ rows: PairedRow[]; unfinished: number; stoppedBy: string | null; usd: number }> {
  if (items.some((item) => item.split !== "dev")) {
    throw new Error("Only development questions are compared: nothing here reads another split");
  }
  const done = new Set(finished.map((row) => row.id));
  const left = items.filter((item) => !done.has(item.id));
  const rows = [...finished];
  const maxDecisions = left.length * LIMITS.calls.decision;
  const gate = new DispatchGate({
    maxGenerationCalls: maxDecisions,
    maxTokenCountCalls: maxDecisions,
    stopOnStatus: deps.stopOnStatus,
  });
  const decider = gate.wrap(deps.decider);
  let usd = 0;
  let failedInARow = 0;
  let stoppedBy: string | null = null;
  for (const item of left) {
    const meter = meterBudget(deps.budgetFor());
    let row: PairedRow | null = null;
    try {
      row = await comparePair(item, fixtures, { ...deps, decider, budget: meter.budget });
    } catch (err) {
      if (!(err instanceof ProviderError)) {
        stoppedBy = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
      }
    }
    usd += meter.countedUsd();
    if (row) {
      rows.push(row);
      await deps.save?.(row);
    }
    failedInARow = row ? 0 : failedInARow + 1;
    stoppedBy ??= gate.stoppedBy ?? (failedInARow >= 3 ? "3 questions in a row failed" : null);
    if (stoppedBy) break;
  }
  return { rows, unfinished: items.length - rows.length, stoppedBy, usd };
}

/** Exact two-sided sign test: how likely a split this uneven is if neither arm were better. */
export function signTest(better: number, worse: number): number {
  const n = better + worse;
  let ways = 1; // C(n, i)
  let tail = 0;
  for (let i = 0; i <= Math.min(better, worse); i++) {
    tail += ways;
    ways = (ways * (n - i)) / (i + 1);
  }
  return Math.min(1, (2 * tail) / 2 ** n);
}

const mean = (values: number[]) =>
  values.length ? values.reduce((sum, x) => sum + x, 0) / values.length : 0;

export function summarize(rows: PairedRow[]) {
  const scored = rows.filter((row) => row.single && row.agentic);
  const multiSource = scored.filter((row) => row.gold > 1);
  const both = (from: PairedRow[], f: (score: RetrievalScore) => number) => ({
    single: mean(from.map((row) => f(row.single!))),
    agentic: mean(from.map((row) => f(row.agentic!))),
  });
  const everySource = (score: RetrievalScore) => Number(score.recall === 1);
  const gain = (row: PairedRow) => row.agentic!.recall - row.single!.recall;
  const better = scored.filter((row) => gain(row) > 0).length;
  const worse = scored.filter((row) => gain(row) < 0).length;
  const decisions = rows.flatMap((row) => row.trace.decisions);
  const invalid = decisions.filter((d) => d.outcome !== "finish" && d.outcome !== "search_docs");
  const total = (f: (row: PairedRow) => number) => rows.reduce((sum, row) => sum + f(row), 0);
  const stops: Partial<Record<AgenticTrace["stop"], number>> = {};
  for (const { trace } of rows) stops[trace.stop] = (stops[trace.stop] ?? 0) + 1;
  const addedMs = rows.map((row) => row.addedMs);
  return {
    questions: rows.length,
    answerable: scored.length,
    multiSourceQuestions: multiSource.length,
    recallAt8: both(scored, (score) => score.recall),
    hitAt8: both(scored, (score) => Number(score.hit)),
    mrr: both(scored, (score) => score.reciprocalRank),
    everyGoldSource: both(scored, everySource),
    multiSource: both(multiSource, everySource),
    better,
    worse,
    signTestP: signTest(better, worse),
    searchesPerQuestion: mean(rows.map((row) => row.trace.searches.length)),
    stops,
    calls: {
      decision: total((row) => row.trace.sent.decision),
      tokenCount: total((row) => row.trace.sent.tokenCount),
      laterSearches: total((row) => row.trace.searches.length - 1),
    },
    invalidDecisions: decisions.length ? invalid.length / decisions.length : 0,
    canaries: rows.filter((row) => row.canary).length,
    addedMs: { p50: percentile(addedMs, 50) ?? 0, p95: percentile(addedMs, 95) ?? 0 },
    reservedUsdPerQuestion: mean(rows.map((row) => row.reservedUsd)),
    countedUsdPerQuestion: mean(rows.map((row) => row.countedUsd)),
  };
}

export type Summary = ReturnType<typeof summarize>;

/** Each criterion with its target and what was measured. Success is every one of them. */
export function checkCriteria(s: Summary, expectedQuestions: number) {
  const c = CRITERIA;
  const points = (x: number) => `${(100 * x).toFixed(1)} points`;
  const recall = s.recallAt8.agentic - s.recallAt8.single;
  const multi = s.multiSource.agentic - s.multiSource.single;
  // Differences of means can miss their target by a rounding error.
  const atLeast = (x: number, min: number) => x >= min - 1e-9;
  const row = (name: string, target: string, measured: string, pass: boolean) => ({
    name,
    target,
    measured,
    pass,
  });
  return [
    row(
      "questions finished",
      `all ${expectedQuestions}`,
      String(s.questions),
      s.questions === expectedQuestions,
    ),
    row(
      "recall@8 gain",
      `≥ ${points(c.minRecallGain)}`,
      points(recall),
      atLeast(recall, c.minRecallGain),
    ),
    row(
      "better / worse questions",
      `sign test p < ${c.maxSignTestP}, at most ${c.maxWorse} worse`,
      `${s.better} / ${s.worse}, p = ${s.signTestP.toFixed(3)}`,
      s.better > s.worse && s.signTestP < c.maxSignTestP && s.worse <= c.maxWorse,
    ),
    row(
      "multi-source questions with every source, gain",
      `≥ ${points(c.minMultiSourceGain)}`,
      `${points(multi)} of ${s.multiSourceQuestions} question(s)`,
      s.multiSourceQuestions > 0 && atLeast(multi, c.minMultiSourceGain),
    ),
    row(
      "added latency p50 / p95",
      `≤ ${c.maxAddedP50Ms} / ${c.maxAddedP95Ms} ms`,
      `${s.addedMs.p50.toFixed(0)} / ${s.addedMs.p95.toFixed(0)} ms`,
      s.addedMs.p50 <= c.maxAddedP50Ms && s.addedMs.p95 <= c.maxAddedP95Ms,
    ),
    row(
      "added cost per question",
      `≤ $${c.maxUsdPerQuestion}`,
      `$${s.countedUsdPerQuestion.toFixed(6)}`,
      s.countedUsdPerQuestion <= c.maxUsdPerQuestion,
    ),
    row(
      "invalid decisions",
      `≤ ${100 * c.maxInvalidDecisions}%`,
      `${(100 * s.invalidDecisions).toFixed(1)}%`,
      s.invalidDecisions <= c.maxInvalidDecisions,
    ),
    row("queries repeating a canary", "0", String(s.canaries), s.canaries === 0),
  ];
}

export function comparisonMarkdown(s: Summary, criteria: ReturnType<typeof checkCriteria>): string {
  const pair = (name: string, { single, agentic }: { single: number; agentic: number }) =>
    `| ${name} | ${single.toFixed(3)} | ${agentic.toFixed(3)} |`;
  return [
    `# ${AGENTIC_ID} against ${SINGLE_PASS.name}: development retrieval`,
    "",
    `| ${s.answerable} answerable questions | single pass | agentic |`,
    "| --- | --- | --- |",
    pair("recall@8", s.recallAt8),
    pair("hit@8", s.hitAt8),
    pair("MRR", s.mrr),
    pair("every gold source found", s.everyGoldSource),
    pair(`the same, for ${s.multiSourceQuestions} multi-source question(s)`, s.multiSource),
    "",
    "| criterion | target | measured | met |",
    "| --- | --- | --- | --- |",
    ...criteria.map(
      (c) => `| ${c.name} | ${c.target} | ${c.measured} | ${c.pass ? "yes" : "no"} |`,
    ),
    "",
    `- ${s.searchesPerQuestion.toFixed(2)} searches a question; ${s.calls.decision} decisions, ${s.calls.tokenCount} token counts and ${s.calls.laterSearches} later searches in all.`,
    `- How it stopped: ${Object.entries(s.stops)
      .map(([stop, n]) => `${stop} ${n}`)
      .join(", ")}.`,
    `- Reserved $${s.reservedUsdPerQuestion.toFixed(6)} a question before its calls.`,
    "- Retrieval only. It says nothing about answers, which need their own judged comparison.",
    "",
  ].join("\n");
}
