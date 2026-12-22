import {
  AnswerError,
  answerFromSources,
  budgetedChatCall,
  isPassThrough,
  type AnswerDeps,
  type AnswerOutcome,
  type AnswerProgress,
} from "../../lib/answer/answer";
import { toSources } from "../../lib/answer/prompt";
import { DispatchRefusedError } from "../../lib/cost/dispatch-gate";
import { chatCostUsd, costUsd } from "../../lib/cost/pricing";
import { meterBudget } from "../../lib/cost/spend-guard";
import type { ChatModel } from "../../lib/llm/chat";
import { ProviderError, ProviderTimeoutError } from "../../lib/llm/errors";
import {
  CorpusNotReadyError,
  hybridSearch,
  type SearchHit,
  type SearchTimings,
} from "../../lib/retrieval/search";
import { CallCeilings, type ProviderCall } from "./ceilings";
import {
  AGENTIC_ID,
  decisionRequest,
  LIMITS,
  queryKey,
  readDecision,
  selectEvidence,
  type Decision,
  type DecisionProblem,
} from "./search-docs";

export interface AgenticDeps extends AnswerDeps {
  /** Decides whether to search again: structured output, at most LIMITS.decisionTokens. */
  decider: ChatModel;
  /** Overall limit for one request, retrieval to validation, as in AskDeps. */
  deadlineMs: number;
}

/** Retrieval alone never calls the answer model. */
export type AgenticRetrievalDeps = Omit<AgenticDeps, "chat">;

export type StopReason =
  | "finished" // the model asked for no more searches
  | "search_limit" // every allowed search was made
  | "repeated_query" // it asked only for searches already made, so none ran
  | "no_new_evidence" // its searches changed nothing the answer would get
  | "invalid_decision" // an unknown tool or a malformed reply, so none ran
  | "context_limit" // the evidence is too long for one decision
  | "provider_error"; // a decision or a later search failed

/** What the agent did, for evaluation and logs only: `query` can be unchecked model output. */
export interface AgenticTrace {
  config: typeof AGENTIC_ID;
  stop: StopReason;
  /** The question itself, then the model's queries. */
  searches: { query: string; hits: string[]; ms: number }[];
  decisions: { outcome: "finish" | "search_docs" | DecisionProblem; ms: number; usd: number }[];
  /** Attempts that reached a provider, and how many of them were retries. */
  sent: Record<ProviderCall, number>;
  retries: number;
}

export interface AgenticEvidence {
  /** The passages to answer from: at most LIMITS.passages. */
  hits: SearchHit[];
  /** The first search's own result: exactly what the single pass would have answered from. */
  firstHits: SearchHit[];
  /** Sums over the searches; totalMs is the whole stage, decisions included. */
  timings: SearchTimings;
  queryTokens: number;
  queryEmbeddingTokens: number;
  /** Everything counted against the budget, unsuccessful attempts included. */
  spend: AnswerOutcome["spend"];
  trace: AgenticTrace;
}

export type AgenticOutcome = AnswerOutcome & { agentic: AgenticTrace };

/** One request's clock, meter, ceilings and signal, shared by everything it does. */
interface Run {
  started: number;
  meter: ReturnType<typeof meterBudget>;
  calls: CallCeilings;
  signal: AbortSignal;
}

/** Runs one request's work under its deadline, which ends it as a timeout. */
async function withinDeadline<T>(
  deps: AgenticRetrievalDeps,
  caller: AbortSignal | undefined,
  work: (run: Run) => Promise<T>,
): Promise<T> {
  caller?.throwIfAborted(); // a cancelled request makes no call at all
  const { decider } = deps;
  if (!decider.structuredOutput || decider.maxTokens > LIMITS.decisionTokens) {
    throw new Error(
      `The decision model needs structured output and at most ${LIMITS.decisionTokens} output tokens`,
    );
  }
  decider.preflight?.("count"); // nor does one whose decisions can't be made
  const deadline = AbortSignal.timeout(deps.deadlineMs);
  try {
    return await work({
      started: performance.now(),
      meter: meterBudget(deps.budget),
      calls: new CallCeilings(),
      signal: caller ? AbortSignal.any([caller, deadline]) : deadline,
    });
  } catch (err) {
    if (err !== deadline.reason) throw err; // a caller's own cancellation stays as it is
    throw new ProviderTimeoutError(`The request didn't finish within ${deps.deadlineMs} ms`, {
      cause: err,
    });
  }
}

/** How answerQuestion reports a failed retrieval; a refused call keeps its own type too. */
function retrievalError(err: unknown): unknown {
  if (err instanceof CorpusNotReadyError) {
    return new AnswerError("corpus_not_ready", err.message, { cause: err });
  }
  if (isPassThrough(err) || err instanceof DispatchRefusedError) return err;
  return new AnswerError("database_error", "Retrieval failed", { cause: err });
}

/**
 * The single pass, then up to two rounds of "is anything missing?". The model's only operation is
 * search_docs, which is the production search with another query. Every round makes a new search
 * or is the last, so there are never more than LIMITS.searches.
 *
 * What fails decides what happens. A provider failure after the first search ends the searching,
 * and the passages already found still stand. A cancellation, the deadline, a refused budget or a
 * cost that can't be known ends the request, as it does everywhere else.
 */
async function retrieve(
  question: string,
  deps: AgenticRetrievalDeps,
  run: Run,
): Promise<AgenticEvidence> {
  const { meter, calls, signal } = run;
  const started = performance.now();
  const found: SearchHit[][] = [];
  const asked = new Set([queryKey(question)]);
  const searches: AgenticTrace["searches"] = [];
  const decisions: AgenticTrace["decisions"] = [];
  const timings = { embedMs: 0, vectorMs: 0, ftsMs: 0, fuseMs: 0 };
  let queryTokens = 0;
  let queryEmbeddingTokens = 0;
  const evidence = () => selectEvidence(found, deps.k);

  const searchDocs = async (query: string): Promise<void> => {
    const embedder = calls.embedder(deps.embedder, { retry: searches.length === 0 });
    const result = await hybridSearch(
      deps.client,
      embedder,
      deps.embedPricing,
      meter.budget,
      query,
      { ...deps.retrieval, corpus: deps.corpus, k: deps.k, signal },
    ).catch((err: unknown) => {
      throw retrievalError(err);
    });
    const hits = deps.adjustHits ? deps.adjustHits(result.hits) : result.hits;
    found.push(hits);
    searches.push({ query, hits: hits.map((h) => h.id), ms: result.timings.totalMs });
    timings.embedMs += result.timings.embedMs;
    timings.vectorMs += result.timings.vectorMs;
    timings.ftsMs += result.timings.ftsMs;
    timings.fuseMs += result.timings.fuseMs;
    queryTokens += result.queryTokens;
    queryEmbeddingTokens += result.queryEmbeddingTokens;
  };

  const decide = async (): Promise<Decision | null> => {
    const request = decisionRequest(
      question,
      searches.map((s) => s.query),
      evidence(),
    );
    if (!request) return null;
    const t = performance.now();
    const { result } = await budgetedChatCall(
      calls.chat(deps.decider, "decision", { retry: false }),
      { ...request, signal },
      { budget: meter.budget, priceOf: deps.priceOf, label: "retrieval decision", signal },
    );
    const decision = readDecision(result);
    decisions.push({
      outcome: decision.action === "invalid" ? decision.problem : decision.action,
      ms: performance.now() - t,
      usd: chatCostUsd(result.usage, deps.priceOf),
    });
    return decision;
  };

  const refine = async (): Promise<StopReason> => {
    while (searches.length < LIMITS.searches) {
      const decision = await decide();
      if (!decision) return "context_limit";
      if (decision.action === "finish") return "finished";
      if (decision.action === "invalid") return "invalid_decision";
      const fresh = decision.queries.filter((query) => {
        const key = queryKey(query);
        const isNew = !asked.has(key);
        asked.add(key);
        return isNew;
      });
      if (fresh.length === 0) return "repeated_query";
      const before = new Set(evidence().map((hit) => hit.id));
      for (const query of fresh.slice(0, LIMITS.searches - searches.length)) {
        await searchDocs(query);
      }
      if (evidence().every((hit) => before.has(hit.id))) return "no_new_evidence";
    }
    return "search_limit";
  };

  await searchDocs(question);
  const stop = await refine().catch((err: unknown): StopReason => {
    if (err instanceof ProviderError) return "provider_error";
    throw err;
  });

  return {
    hits: evidence(),
    firstHits: found[0]!,
    timings: { ...timings, totalMs: performance.now() - started },
    queryTokens,
    queryEmbeddingTokens,
    spend: { countedUsd: meter.countedUsd(), calls: meter.calls },
    trace: {
      config: AGENTIC_ID,
      stop,
      searches,
      decisions,
      sent: calls.sent,
      retries: calls.retries,
    },
  };
}

/** Agentic retrieval alone, with the same limits and accounting as a whole request. */
export function retrieveAgentically(
  question: string,
  deps: AgenticRetrievalDeps,
  options: { signal?: AbortSignal } = {},
): Promise<AgenticEvidence> {
  return withinDeadline(deps, options.signal, (run) => retrieve(question, deps, run));
}

/**
 * answerQuestion with agentic retrieval in place of the single pass. Everything after retrieval
 * is the production path itself: its prompt, generation, citation check and refusals.
 *
 * Citation ids are assigned once, to the final passages. The `sources` event carries those and
 * nothing a decision saw or wrote. answerFromSources starts at the prompt, so its time, embedding
 * and spending totals are replaced here with the whole request's. `costUsd.answer` stays the
 * served answer alone; decisions are in `spend` and `agentic`.
 */
export function answerAgentically(
  question: string,
  deps: AgenticDeps,
  options: { signal?: AbortSignal; onProgress?: (event: AnswerProgress) => void } = {},
): Promise<AgenticOutcome> {
  const { onProgress = () => {} } = options;
  return withinDeadline(deps, options.signal, async (run) => {
    const { meter, calls, signal, started } = run;
    deps.chat.preflight?.("count");
    onProgress({ type: "status", phase: "retrieving" });
    const found = await retrieve(question, deps, run);
    const outcome = await answerFromSources(
      question,
      toSources(found.hits),
      {
        chat: calls.chat(deps.chat, "answer", { retry: true }),
        priceOf: deps.priceOf,
        budget: meter.budget,
        ...(deps.retryBackoffMs && { retryBackoffMs: deps.retryBackoffMs }),
      },
      { signal, onProgress },
    );
    return {
      ...outcome,
      timings: {
        ...outcome.timings,
        retrieval: found.timings,
        totalMs: performance.now() - started,
      },
      usage: {
        ...outcome.usage,
        queryTokensEstimated: found.queryTokens,
        queryEmbeddingTokens: found.queryEmbeddingTokens,
      },
      costUsd: {
        ...outcome.costUsd,
        queryEmbedding: costUsd(deps.embedPricing, found.queryEmbeddingTokens),
      },
      spend: { countedUsd: meter.countedUsd(), calls: meter.calls },
      agentic: { ...found.trace, sent: calls.sent, retries: calls.retries },
    };
  });
}
