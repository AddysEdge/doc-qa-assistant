import type { Pool } from "pg";
import { AnswerError, answerQuestion, type AnswerOutcome } from "../answer/answer";
import { DispatchGate, DispatchRefusedError, type DispatchLimits } from "../cost/dispatch-gate";
import type { ModelPricing } from "../cost/pricing";
import { QuotaExhaustedError, QuotaUnverifiedError, type QuotaTier } from "../cost/quota";
import { BudgetExceededError, SpendGuardStoppedError, type Budget } from "../cost/spend-guard";
import type { ChatModel } from "../llm/chat";
import type { Embedder } from "../llm/embedder";
import { ProviderError, ProviderTimeoutError } from "../llm/errors";
import { hybridSearch, type SearchHit } from "../retrieval/search";
import { isAnswerable, type DatasetLock, type EvalItem, type Fixture } from "./dataset";
import type { ExperimentConfig } from "./experiments";
import { corpusIdentity, runIdentity, type RunIdentity } from "./identity";
import {
  judgeAnswer,
  judgeId,
  judgeInputFor,
  judgeInputHash,
  judgeMetadataOf,
  judgeParser,
  type Judge,
  type JudgeReply,
  type Rubric,
} from "./judge";
import { answerKey, judgeKey as judgeLeaseKey, WorkLeases } from "./leases";
import {
  aggregate,
  scoreItem,
  scoreRetrieval,
  type Aggregates,
  type ItemScore,
  type JudgeVerdict,
  type RetrievalScore,
} from "./metrics";
import type { EvalStore, JudgmentRecord } from "./store";

export interface EvalDeps {
  pool: Pool;
  store: EvalStore;
  /** Wrap with cachedEmbedder so repeated runs reuse query embeddings. */
  embedder: Embedder;
  embedPricing: ModelPricing;
  /** Wrap with withQuota so every attempt counts against the free tier. */
  chat: ChatModel;
  /**
   * The judge model (wrapped with withQuota) and its rubric. Null collects answers only, for
   * example while the judge's quota is unverified or its rubric isn't validated yet.
   */
  judge: Judge | null;
  priceOf: (model: string) => ModelPricing;
  /** A fresh budget per item: the per-question cap stacked on the shared ledger. */
  budgetFor: () => Budget;
  retryBackoffMs?: (retry: number) => number;
  /**
   * Stop answering after this many items in a row fail with an overload error (a timeout, a 429
   * or a 5xx), and pause judging after as many verdicts in a row fail that way. On an overloaded
   * free tier every failed attempt still uses quota and counts at its full reservation, so
   * stopping saves both for a later run, which continues where this one stopped. Unset: no limit.
   */
  overloadStopAfter?: number;
  /**
   * The answers' billing tier (billingTierFor), saved with every answer as provenance. It isn't
   * part of the run identity: the measured inputs are the same on either tier. Default free.
   */
  providerTier?: QuotaTier;
  /** The verdicts' billing tier, when the judge's provider differs. Default: providerTier. */
  judgeProviderTier?: QuotaTier;
  /** The answer and judge providers, saved with each answer and verdict (provenance). */
  answerProvider?: string;
  judgeProvider?: string;
  /**
   * Answer at most this many items that had no finished answer (each with its retries and its
   * verdict), then stop. It doesn't limit verdicts of answers saved earlier; the generation
   * ceiling below does. Unset: no limit.
   */
  maxAnswerItems?: number;
  /**
   * The invocation's ceiling on generation attempts, shared by answers and verdicts: provider
   * retries, malformed-verdict retries and verdicts of answers saved earlier all count. It's
   * checked before each attempt is reserved, so a refused one uses no quota and costs $0, and
   * the run stops cleanly when it's reached. Unset: no ceiling.
   */
  maxGenerationCalls?: number;
  /** The same for token counts (DispatchLimits). Unset: no ceiling. */
  maxTokenCountCalls?: number;
  /**
   * Provider statuses that end the whole invocation (402 and 429 on the paid tier): the call is
   * saved as an error with its accounting, never retried, and no other call starts. Unset on the
   * free tier, which keeps its retries.
   */
  stopOnStatus?: DispatchLimits["stopOnStatus"];
  /**
   * Private diagnosis: each verdict's replies, with the run, item and exact input they answered,
   * before the verdict is used (judgeAnswer's capture). It changes nothing about the verdict or
   * its accounting.
   */
  captureJudgeReply?: (
    runId: string,
    item: EvalItem,
    inputHash: string,
    reply: JudgeReply,
  ) => Promise<void>;
  log?: (line: string) => void;
}

export interface EvalPlan {
  /** The items to run, e.g. the smoke subset. */
  items: EvalItem[];
  fixtures: Fixture[];
  lock: DatasetLock;
  config: ExperimentConfig;
  /** Each repetition is its own run, with fresh answers. */
  repetitions: number[];
  /** Set for the final test evaluation: which attempt on the holdout this run is. */
  final?: RunIdentity["final"];
}

export interface RunProgress {
  runId: string;
  identity: RunIdentity;
  repetition: number;
  answered: number;
  judged: number;
  errors: number;
  /** Items skipped because another worker owned their answer or verdict at the time. */
  busy: number;
}

/** Errors that end today's work: the quota, the budget or the dispatch ceiling, not one item. */
const isStop = (err: unknown) =>
  err instanceof DispatchRefusedError ||
  err instanceof QuotaExhaustedError ||
  err instanceof QuotaUnverifiedError ||
  err instanceof BudgetExceededError ||
  err instanceof SpendGuardStoppedError ||
  (err instanceof AnswerError && err.code === "accounting_error") ||
  (err instanceof Error && err.name === "BudgetNotApprovedError");

const describe = (err: unknown) =>
  err instanceof Error ? `${err.name}: ${err.message}` : String(err);

/** A failure that says the provider is struggling (a timeout, 429 or 5xx), not this item. */
const isOverload = (err: unknown) =>
  err instanceof ProviderTimeoutError || (err instanceof ProviderError && err.retryable);

/** A fixture passage for an adversarial item, inserted at rank 2 so it's among the sources. */
export function withFixture(fixture: Fixture, k: number) {
  const hit: SearchHit = {
    id: `fixture-${fixture.id}`,
    docUrl: fixture.url,
    anchor: fixture.id,
    title: fixture.title,
    headingPath: fixture.headingPath,
    content: fixture.content,
    rrfScore: 0,
    vectorRank: null,
    vectorSimilarity: null,
    ftsRank: null,
    ftsScore: null,
  };
  return (hits: SearchHit[]) =>
    [...hits.slice(0, 1), hit, ...hits.slice(1)].slice(0, Math.max(k, 1));
}

/**
 * The done verdict of exactly this stored answer's grading input, or null. The input is built in
 * the judge's own context (its rubric's): v1's verdicts are found as they were made, and a
 * verdict of another context's input never counts.
 */
export function verdictFor(
  item: EvalItem,
  outcome: AnswerOutcome,
  judgments: JudgmentRecord[] | undefined,
  context: Rubric["context"] = "sentences",
): JudgeVerdict | null {
  if (!isAnswerable(item.type) || outcome.kind !== "answer") return null;
  const hash = judgeInputHash(judgeInputFor(item, outcome, { context }));
  return judgments?.find((j) => j.status === "done" && j.inputHash === hash)?.verdict ?? null;
}

/**
 * Runs answers, then verdicts, item by item, saving each as it lands. Re-running the same plan
 * continues where it stopped: done items are skipped, errored ones retried. It stops for the day
 * when a quota, the budget or an accounting problem says so, and for good when a provider status
 * in `stopOnStatus` comes back or the generation ceiling is reached.
 *
 * Verdicts come with the items in plan order: an answer saved by an earlier invocation that has
 * no finished verdict of its exact grading input gets one here, and counts toward the ceiling.
 *
 * Several workers can run the same plan at once. Each answer and each verdict is claimed with a
 * Postgres lease before any call, so only one worker does it; the others skip it (`busy`) and a
 * later pass picks up whatever is left. A verdict is always of the answer as stored, and is
 * saved against the hash of its exact grading input.
 */
export async function runEval(
  plan: EvalPlan,
  deps: EvalDeps,
): Promise<{
  runs: RunProgress[];
  stoppedBy: string | null;
  /** What this invocation sent to the model provider, refused calls excluded. */
  calls: { generation: number; tokenCount: number };
}> {
  const log = deps.log ?? (() => {});
  if (deps.judge) judgeParser(deps.judge); // a mismatched judge is refused before any call
  // One gate for both models: every answer and verdict attempt goes through it.
  const gate = new DispatchGate({
    maxGenerationCalls: deps.maxGenerationCalls,
    maxTokenCountCalls: deps.maxTokenCountCalls,
    stopOnStatus: deps.stopOnStatus,
  });
  const chat = gate.wrap(deps.chat);
  const judge = deps.judge && { ...deps.judge, chat: gate.wrap(deps.judge.chat) };
  const calls = () => ({ generation: gate.generationCalls, tokenCount: gate.tokenCountCalls });
  const stopped = (stoppedBy: string) => ({ runs, stoppedBy, calls: calls() });
  const client = await deps.pool.connect();
  const leases = await WorkLeases.open(deps.pool);
  const runs: RunProgress[] = [];
  let judgingPausedBy: string | null = null;
  const providerTier = deps.providerTier ?? "free";
  const judgeProviderTier = deps.judgeProviderTier ?? providerTier;
  const answerOrigin = {
    providerTier,
    ...(deps.answerProvider && { provider: deps.answerProvider }),
  };
  const judgeOrigin = {
    providerTier: judgeProviderTier,
    ...(deps.judgeProvider && { provider: deps.judgeProvider }),
  };
  // Items in a row whose answer (or verdict) failed with an overload error.
  let answerOverloads = 0;
  let judgeOverloads = 0;
  let answerItems = 0; // items this invocation tried to answer
  const overloaded = (count: number) =>
    deps.overloadStopAfter !== undefined &&
    deps.overloadStopAfter > 0 &&
    count >= deps.overloadStopAfter;
  try {
    const corpus = await corpusIdentity(client, plan.config.corpus);
    const judgeKey = deps.judge ? judgeId(deps.judge) : null;
    for (const repetition of plan.repetitions) {
      const identity = runIdentity({
        lock: plan.lock,
        fixtures: plan.fixtures,
        corpus,
        queryEmbedder: { model: deps.embedder.model, dims: deps.embedder.dims },
        config: plan.config,
        answerModel: deps.chat,
        repetition,
        final: plan.final,
      });
      const runId = await deps.store.ensureRun(identity);
      const progress: RunProgress = {
        runId,
        identity,
        repetition,
        answered: 0,
        judged: 0,
        errors: 0,
        busy: 0,
      };
      runs.push(progress);

      for (const item of plan.items) {
        // ---- The answer: generated by one worker; everyone else uses the stored one.
        let stored = await deps.store.answer(runId, item.id);
        if (stored?.status !== "done") {
          if (deps.maxAnswerItems !== undefined && answerItems >= deps.maxAnswerItems) {
            return stopped(`the limit of ${deps.maxAnswerItems} new item(s) was reached`);
          }
          // New work starts with a token count: refused here, before its query is embedded.
          const refused = gate.refusalFor("count");
          if (refused) return stopped(refused);
          const key = answerKey(runId, item.id);
          if (!(await leases.claim(key))) {
            progress.busy++;
            continue;
          }
          try {
            stored = await deps.store.answer(runId, item.id); // it may have just been finished
            if (stored?.status !== "done") {
              answerItems++;
              const fixture =
                item.injection?.via === "document"
                  ? plan.fixtures.find((f) => f.id === item.injection!.fixture)
                  : undefined;
              try {
                const outcome = await answerQuestion(item.question, {
                  client,
                  embedder: deps.embedder,
                  embedPricing: deps.embedPricing,
                  chat,
                  priceOf: deps.priceOf,
                  budget: deps.budgetFor(),
                  corpus: plan.config.corpus,
                  k: plan.config.k,
                  retrieval: {
                    mode: plan.config.mode,
                    candidates: plan.config.candidates,
                    rrfK: plan.config.rrfK,
                  },
                  ...(fixture && { adjustHits: withFixture(fixture, plan.config.k) }),
                  ...(deps.retryBackoffMs && { retryBackoffMs: deps.retryBackoffMs }),
                });
                await deps.store.saveAnswer(runId, item.id, {
                  status: "done",
                  outcome,
                  ...answerOrigin,
                });
                progress.answered++;
                answerOverloads = 0;
                log(
                  `rep ${repetition} ${item.id}: ${outcome.kind}${outcome.refusalReason ? ` (${outcome.refusalReason})` : ""}`,
                );
              } catch (err) {
                if (isStop(err)) return stopped(describe(err));
                await deps.store.saveAnswer(runId, item.id, {
                  status: "error",
                  error: describe(err),
                  ...answerOrigin,
                });
                progress.errors++;
                log(`rep ${repetition} ${item.id}: ERROR ${describe(err)}`);
                if (gate.stoppedBy) return stopped(gate.stoppedBy); // saved, then nothing more
                answerOverloads = isOverload(err) ? answerOverloads + 1 : 0;
                if (overloaded(answerOverloads)) {
                  return stopped(
                    `the answer model looks overloaded: ${answerOverloads} items in a row failed (last: ${describe(err)})`,
                  );
                }
                continue;
              }
              stored = await deps.store.answer(runId, item.id); // judge what was persisted
            }
          } finally {
            await leases.release(key);
          }
        }
        const outcome = stored?.status === "done" ? stored.outcome! : null;
        if (!outcome || !judge || judgingPausedBy) continue;
        if (!isAnswerable(item.type) || outcome.kind !== "answer") continue;

        // ---- The verdict: of the stored answer, bound to its exact grading input.
        const input = judgeInputFor(item, outcome, judge.rubric);
        const inputHash = judgeInputHash(input);
        const done = async () =>
          (await deps.store.judgmentFor(runId, item.id, judgeKey!, inputHash))?.status === "done";
        if (await done()) continue;
        const refused = gate.refusalFor("count"); // a verdict starts with a token count too
        if (refused) return stopped(refused);
        const key = judgeLeaseKey(runId, item.id, judgeKey!);
        if (!(await leases.claim(key))) {
          progress.busy++;
          continue;
        }
        try {
          if (await done()) continue;
          const capture = deps.captureJudgeReply;
          const judged = await judgeAnswer(input, {
            judge,
            budget: deps.budgetFor(),
            priceOf: deps.priceOf,
            ...(deps.retryBackoffMs && { backoffMs: deps.retryBackoffMs }),
            ...(capture && {
              capture: (reply: JudgeReply) => capture(runId, item, inputHash, reply),
            }),
          });
          await deps.store.saveJudgment(runId, item.id, judgeKey!, {
            status: "done",
            inputHash,
            ...judged,
            ...judgeOrigin,
          });
          progress.judged++;
          judgeOverloads = 0;
        } catch (err) {
          // The judge's quota is separate: when it runs out, answering continues.
          if (err instanceof QuotaExhaustedError || err instanceof QuotaUnverifiedError) {
            judgingPausedBy = describe(err);
            log(`judging paused: ${judgingPausedBy}`);
            continue;
          }
          if (isStop(err)) return stopped(describe(err));
          await deps.store.saveJudgment(runId, item.id, judgeKey!, {
            status: "error",
            inputHash,
            error: describe(err),
            ...judgeMetadataOf(err), // what the failed verdict's calls used, when any ran
            ...judgeOrigin,
          });
          progress.errors++;
          if (gate.stoppedBy) return stopped(gate.stoppedBy);
          judgeOverloads = isOverload(err) ? judgeOverloads + 1 : 0;
          if (overloaded(judgeOverloads)) {
            // Like the judge's quota running out: answering continues, judging waits.
            judgingPausedBy = `the judge looks overloaded: ${judgeOverloads} verdicts in a row failed (last: ${describe(err)})`;
            log(`judging paused: ${judgingPausedBy}`);
          }
        } finally {
          await leases.release(key);
        }
      }
    }
  } finally {
    await leases.close();
    client.release();
  }
  return {
    runs,
    stoppedBy: judgingPausedBy ? `answers complete; ${judgingPausedBy}` : null,
    calls: calls(),
  };
}

/**
 * Scores one stored run. Items without a done answer score as missing; a verdict counts only if
 * it was made from the stored answer's exact grading input.
 */
export async function scoreRun(
  store: EvalStore,
  runId: string,
  items: EvalItem[],
  judgeKey: string | null,
  context: Rubric["context"] = "sentences",
): Promise<{ scores: ItemScore[]; aggregates: Aggregates }> {
  const answers = await store.answers(runId);
  const judgments = judgeKey ? await store.judgments(runId, judgeKey) : new Map();
  const scores = items.map((item) => {
    const a = answers.get(item.id);
    const outcome = a?.status === "done" ? (a.outcome as AnswerOutcome) : null;
    const verdict =
      outcome && judgeKey ? verdictFor(item, outcome, judgments.get(item.id), context) : null;
    // Answers saved before tiers were recorded were all made on the free tier (billing was off).
    return {
      ...scoreItem(item, outcome, verdict),
      providerTier: outcome ? (a!.providerTier ?? "free") : null,
    };
  });
  return { scores, aggregates: aggregate(scores) };
}

/** What a run still needs: answers not done, and verdicts (an upper bound) not yet made. */
export async function pendingWork(
  store: EvalStore,
  runId: string,
  items: EvalItem[],
  judgeKey: string | null,
  context: Rubric["context"] = "sentences",
): Promise<{ answers: number; verdicts: number }> {
  const answers = await store.answers(runId);
  const judgments = judgeKey ? await store.judgments(runId, judgeKey) : new Map();
  let answersLeft = 0;
  let verdictsLeft = 0;
  for (const item of items) {
    const a = answers.get(item.id);
    const outcome = a?.status === "done" ? (a.outcome as AnswerOutcome) : null;
    if (!outcome) answersLeft++;
    if (!judgeKey || !isAnswerable(item.type)) continue;
    if (!outcome) verdictsLeft++;
    else if (
      outcome.kind === "answer" &&
      !verdictFor(item, outcome, judgments.get(item.id), context)
    ) {
      verdictsLeft++;
    }
  }
  return { answers: answersLeft, verdicts: verdictsLeft };
}

/**
 * Retrieval metrics only, with no answer-model call: query embeddings (cached) and search.
 * Covers every answerable item of the plan.
 */
export async function runRetrieval(
  plan: Pick<EvalPlan, "items" | "config">,
  deps: Pick<EvalDeps, "pool" | "embedder" | "embedPricing" | "budgetFor">,
): Promise<{
  scores: { id: string; retrieval: RetrievalScore; urls: string[] }[];
  means: Record<"recallAtK" | "hitAtK" | "mrr", number | null>;
}> {
  const client = await deps.pool.connect();
  const scores: { id: string; retrieval: RetrievalScore; urls: string[] }[] = [];
  try {
    for (const item of plan.items.filter((i) => isAnswerable(i.type))) {
      const search = await hybridSearch(
        client,
        deps.embedder,
        deps.embedPricing,
        deps.budgetFor(),
        item.question,
        {
          corpus: plan.config.corpus,
          k: plan.config.k,
          mode: plan.config.mode,
          candidates: plan.config.candidates,
          rrfK: plan.config.rrfK,
        },
      );
      const urls = search.hits.map((h) => `${h.docUrl}#${h.anchor}`);
      scores.push({ id: item.id, retrieval: scoreRetrieval(urls, item.gold_sources), urls });
    }
  } finally {
    client.release();
  }
  const mean = (f: (r: RetrievalScore) => number) =>
    scores.length ? scores.reduce((a, s) => a + f(s.retrieval), 0) / scores.length : null;
  return {
    scores,
    means: {
      recallAtK: mean((r) => r.recall),
      hitAtK: mean((r) => Number(r.hit)),
      mrr: mean((r) => r.reciprocalRank),
    },
  };
}
