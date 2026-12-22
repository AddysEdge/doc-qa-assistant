import type { ClientBase, Pool } from "pg";
import { checkCitations, type CitationCheck } from "../citations/validate";
import { chatCostUsd, costUsd, type ModelPricing } from "../cost/pricing";
import {
  BudgetExceededError,
  callWithBudget,
  meterBudget,
  SpendGuardStoppedError,
  type Budget,
  type MeteredCall,
} from "../cost/spend-guard";
import type { ChatModel, ChatPhase, ChatRequest, ChatResult, ChatUsageEntry } from "../llm/chat";
import type { Embedder } from "../llm/embedder";
import { ProviderError, ProviderResponseError } from "../llm/errors";
import {
  CorpusNotReadyError,
  hybridSearch,
  type SearchHit,
  type SearchOptions,
  type SearchTimings,
} from "../retrieval/search";
import { buildUserMessage, toSources, type Source } from "./prompt";
import {
  answerProtocolFor,
  deliveredSources,
  decodeAnswer,
  type AnswerProtocol,
  type FormatProblem,
} from "./protocol";
import { REFUSAL_TEXT } from "./refusal";

export type AnswerErrorCode =
  | "answer_incomplete"
  | "database_error"
  | "corpus_not_ready"
  | "accounting_error"
  | "prompt_too_large";

/** An operational failure that isn't a provider or budget error. Never shown as a refusal. */
export class AnswerError extends Error {
  constructor(
    readonly code: AnswerErrorCode,
    message: string,
    options?: ErrorOptions,
  ) {
    super(message, options);
    this.name = "AnswerError";
  }
}

export type AnswerPhase = "retrieving" | "generating" | "thinking" | "writing" | "validating";

export type AnswerProgress =
  { type: "status"; phase: AnswerPhase } | { type: "sources"; sources: Source[] };

export type RefusalReason =
  | "insufficient_evidence" // the model said REFUSAL_TEXT
  | "validation_failed" // the model answered, but the citations failed the check
  | "no_sources" // retrieval found nothing, so the model was never called
  | "model_declined"; // a safety classifier or the model declined (stop_reason "refusal")

export interface AnswerOutcome {
  kind: "answer" | "refusal";
  /** What the user is shown: the validated answer, REFUSAL_TEXT, or a decline notice. */
  text: string;
  refusalReason: RefusalReason | null;
  sources: Source[];
  /**
   * The citation check of rawText. Null when the model wasn't called. When a structured reply
   * fails its format check, there's no text to check: this is the check of "", and
   * `structured.problems` says why.
   */
  check: CitationCheck | null;
  /**
   * The answer text the citation check read, for result files and evals only, never sent to the
   * browser unvalidated: the model's own text under the markdown protocol; under the structured
   * protocol, the deterministic rendering of its reply (null when the reply failed the format
   * check or the model declined; the reply itself is `structured.providerText`).
   */
  rawText: string | null;
  /** Only under the structured protocol (answer-units-1); absent on every earlier outcome. */
  structured?: StructuredRecord;
  /**
   * Only under a deliberately degraded control (answer/protocol.ts): the retrieved sources the
   * prompt left out. `sources` still lists everything retrieved; only `deliveredIds` could be cited.
   */
  delivery?: {
    protocol: string;
    withheldTopRanked: number;
    deliveredIds: string[];
    withheldIds: string[];
  };
  stopReason: string | null;
  refusalCategory: string | null;
  model: { requested: string; servedBy: string | null; fallbackUsed: boolean };
  timings: {
    retrieval: SearchTimings;
    countMs: number;
    generationMs: number;
    validationMs: number;
    totalMs: number;
  };
  usage: {
    queryTokensEstimated: number;
    queryEmbeddingTokens: number;
    countedInputTokens: number | null;
    /** Usage of the served answer only (several entries if a refusal fallback ran). */
    chat: ChatUsageEntry[];
  };
  /** List prices from provider-reported usage. Not billed amounts, which the app can't see. */
  costUsd: {
    /** The served answer's usage. Failed attempts aren't in here; see `spend`. */
    answer: number;
    queryEmbedding: number;
    /** What the successful answer attempt reserved: an estimate with a margin. */
    reservation: number;
  };
  /**
   * Everything this request counted against its budgets, call by call: the query embedding, the
   * token count, and every answer attempt. Failed and cancelled attempts count at their full
   * reservation, because they may have been billed. List prices, not billed amounts.
   */
  spend: { countedUsd: number; calls: MeteredCall[] };
}

export interface StructuredRecord {
  protocol: AnswerProtocol["id"];
  /** The provider's reply exactly as received: JSON under the schema, unvalidated. Never shown. */
  providerText: string;
  /** Why the reply failed the format check: empty when it passed, or when the model declined. */
  problems: FormatProblem[];
}

export interface AnswerDeps {
  /**
   * Runs retrieval's reads. Where requests run concurrently, pass the pool itself: each read then
   * borrows a connection and returns it. A connection checked out for the whole call is still held
   * while the budget and the quota wait for their own from the same pool, so enough calls at once
   * take every connection and none of them can finish.
   */
  client: ClientBase | Pool;
  embedder: Embedder;
  embedPricing: ModelPricing;
  chat: ChatModel;
  priceOf: (model: string) => ModelPricing;
  /** Every external call reserves against this: query embedding, token count, answer. */
  budget: Budget;
  corpus: string;
  k: number;
  retryBackoffMs?: (retry: number) => number;
  /** Retrieval settings beyond corpus and k, which the eval experiments vary. */
  retrieval?: Pick<SearchOptions, "mode" | "candidates" | "rrfK">;
  /** Eval only: edits the retrieved hits before they become sources (adversarial fixtures). */
  adjustHits?: (hits: SearchHit[]) => SearchHit[];
}

export const DECLINED_TEXT = "The model declined to answer this question.";

/**
 * What one answer attempt reserves before the call. This is NOT a guaranteed upper bound:
 * - Output reserves `reservedOutputTokens`: max_tokens (thinking included) for Anthropic, which
 *   enforces it; twice maxOutputTokens for Gemini, whose thinking is reported to overshoot it.
 * - Input is an estimate with a margin: the provider's token count + 2% + 50. Anthropic
 *   documents count_tokens as an estimate that "might differ by a small amount"; Gemini's
 *   countTokens runs the model's tokenizer, but neither publishes an upper bound.
 * - If a refusal fallback runs (Anthropic only), the fallback model gets the same input plus the
 *   declined attempt's partial text (at most max_tokens), and both attempts are billed.
 * If a call ever costs more than this, the guard records the overrun and refuses every later
 * reservation. Calls already in flight still finish, so the cap can be exceeded by their
 * overruns: possibly several at once for concurrent UI requests, at most one for the sequential
 * live verifier.
 */
export function answerReservationUsd(
  countedInputTokens: number,
  chat: Pick<ChatModel, "model" | "fallbackModel" | "maxTokens" | "reservedOutputTokens">,
  priceOf: (model: string) => ModelPricing,
): number {
  const input = Math.ceil(countedInputTokens * 1.02) + 50;
  const pricing = priceOf(chat.model);
  // Rates that stop at a prompt size (Haiku 5.5: 100,000 tokens) can't price a larger prompt.
  // The estimate with its margin decides, so a prompt near the line is refused, not guessed.
  if (pricing.maxPromptTokens !== undefined && input > pricing.maxPromptTokens) {
    throw new AnswerError(
      "prompt_too_large",
      `The prompt (about ${input} tokens) is over the ${pricing.maxPromptTokens.toLocaleString("en-US")} tokens ` +
        `${chat.model}'s recorded rates cover, so it wasn't sent`,
    );
  }
  let usd = costUsd(pricing, input, chat.reservedOutputTokens ?? chat.maxTokens);
  if (chat.fallbackModel) {
    usd += costUsd(priceOf(chat.fallbackModel), input + chat.maxTokens, chat.maxTokens);
  }
  return usd;
}

/**
 * Why a model response's cost can't be trusted, or null if it can. The response must come from
 * a model we asked for (the answer model or its fallback), report usage, and use only priced
 * models and whole, non-negative token counts.
 */
export function accountingProblem(
  result: ChatResult,
  chat: Pick<ChatModel, "model" | "fallbackModel">,
  priceOf: (model: string) => ModelPricing,
): string | null {
  const requested = new Set([chat.model, ...(chat.fallbackModel ? [chat.fallbackModel] : [])]);
  if (!requested.has(result.servedBy))
    return `served by "${result.servedBy}", which wasn't requested`;
  if (result.usage.length === 0) return "the response reported no usage";
  for (const u of result.usage) {
    if (!requested.has(u.model)) return `usage for "${u.model}", which wasn't requested`;
    const counts = {
      inputTokens: u.inputTokens,
      outputTokens: u.outputTokens,
      cacheCreationInputTokens: u.cacheCreationInputTokens,
      cacheReadInputTokens: u.cacheReadInputTokens,
    };
    // Checks each field by name: a find() for the bad value can't tell undefined from "none".
    for (const [field, n] of Object.entries(counts)) {
      if (!Number.isSafeInteger(n) || n < 0) {
        return `invalid token count ${field}=${String(n)} for "${u.model}"`;
      }
    }
    let pricing: ModelPricing;
    try {
      pricing = priceOf(u.model);
    } catch {
      return `no price for "${u.model}"`;
    }
    const prompt = u.inputTokens + u.cacheCreationInputTokens + u.cacheReadInputTokens;
    if (pricing.maxPromptTokens !== undefined && prompt > pricing.maxPromptTokens) {
      return `a prompt of ${prompt} tokens is over the ${pricing.maxPromptTokens.toLocaleString("en-US")} tokens "${u.model}"'s recorded rates cover`;
    }
  }
  return null;
}

export interface BudgetedChatResult {
  result: ChatResult;
  countedInputTokens: number;
  /** What the successful attempt reserved: an estimate with a margin. */
  reservation: number;
  countMs: number;
  generationMs: number;
}

/**
 * One model call under the budget: a free token count, a reservation sized from it, then the call
 * (retried by the guard on retryable failures). A response whose cost can't be known, because it
 * couldn't be read or its usage is unusable, settles as NaN: every budget counts the full
 * reservation and stops, and the call fails with accounting_error. Used for answers and, in the
 * eval harness, for the judge.
 *
 * The model's preflight runs first and before every attempt, retries included, ahead of its
 * reservation: an unverified quota or a closed dispatch gate ends the call with nothing reserved
 * or sent. Token-count attempts ask about "count"; generation attempts ask about "generate", so
 * a request whose count succeeded can still generate once no further count is allowed.
 */
export async function budgetedChatCall(
  chat: ChatModel,
  request: ChatRequest,
  options: {
    budget: Budget;
    priceOf: (model: string) => ModelPricing;
    /** "answer" or "judge": names the ledger rows and the error message. */
    label: string;
    signal?: AbortSignal;
    backoffMs?: (retry: number) => number;
    onPhase?: (phase: ChatPhase) => void;
  },
): Promise<BudgetedChatResult> {
  const { budget, priceOf, label, signal, onPhase } = options;
  const backoff = options.backoffMs ? { backoffMs: options.backoffMs } : {};
  const beforeCount = () => chat.preflight?.("count");
  const beforeGenerate = () => chat.preflight?.("generate");
  beforeCount();

  // count_tokens is free, but it's still an external call, so it goes through the budget at $0.
  let t = performance.now();
  const countedInputTokens = await callWithBudget(
    budget,
    {
      label: `count ${label} input tokens`,
      worstCaseUsd: 0,
      signal,
      beforeAttempt: beforeCount,
      ...backoff,
    },
    async () => ({ value: await chat.countInputTokens(request), actualUsd: 0 }),
  );
  const countMs = performance.now() - t;
  if (!Number.isSafeInteger(countedInputTokens) || countedInputTokens < 0) {
    throw new AnswerError("accounting_error", `count_tokens returned ${countedInputTokens}`);
  }
  const reservation = answerReservationUsd(countedInputTokens, chat, priceOf);

  t = performance.now();
  // Set when the cost can't be known: a response we couldn't read, or unusable usage. That
  // attempt settles as NaN, so every budget counts the full reservation and stops, and nothing
  // else is spent until a person looks.
  let problem: string | null = null;
  let result: ChatResult | null = null;
  const accountingError = (cause?: unknown) =>
    new AnswerError("accounting_error", `Can't account for the ${label}'s cost: ${problem}`, {
      cause,
    });
  try {
    result = await callWithBudget<ChatResult | null>(
      budget,
      { label, worstCaseUsd: reservation, signal, beforeAttempt: beforeGenerate, ...backoff },
      async () => {
        let r: ChatResult;
        try {
          r = await chat.generate(request, onPhase);
        } catch (err) {
          if (!(err instanceof ProviderResponseError)) throw err; // counted at its reservation
          problem = err.message;
          return { value: null, actualUsd: Number.NaN };
        }
        problem = accountingProblem(r, chat, priceOf);
        return { value: r, actualUsd: problem ? Number.NaN : chatCostUsd(r.usage, priceOf) };
      },
    );
  } catch (err) {
    if (problem) throw accountingError(err);
    throw err;
  }
  // Every budget here throws on a NaN settlement; this covers one that doesn't.
  if (problem || !result) throw accountingError();
  return { result, countedInputTokens, reservation, countMs, generationMs: performance.now() - t };
}

export const isPassThrough = (err: unknown) =>
  err instanceof ProviderError ||
  err instanceof BudgetExceededError ||
  err instanceof SpendGuardStoppedError ||
  err instanceof CorpusNotReadyError ||
  (err instanceof Error && /^(?:\w*AbortError|TimeoutError)$/.test(err.name)) ||
  (err instanceof Error && err.name === "BudgetNotApprovedError");

/**
 * question → hybrid retrieval → model answer → citation check → answer or refusal. Under the
 * structured protocol (answer/protocol.ts), the model's JSON is format-checked and rendered
 * first, and the citation check reads the rendering.
 * The model's text is fully buffered and checked here; callers only ever see `outcome.text`.
 * The model's preflight runs before retrieval, so a model that mustn't be called (unverified
 * limits) costs no query embedding or token count either.
 */
export async function answerQuestion(
  question: string,
  deps: AnswerDeps,
  options: { signal?: AbortSignal; onProgress?: (event: AnswerProgress) => void } = {},
): Promise<AnswerOutcome> {
  const { signal, onProgress = () => {} } = options;
  signal?.throwIfAborted(); // a cancelled request makes no call at all
  deps.chat.preflight?.("count"); // nor does one the model can't answer: no wasted embedding
  const started = performance.now();
  const protocol = answerProtocolFor(deps.chat);
  const meter = meterBudget(deps.budget);

  onProgress({ type: "status", phase: "retrieving" });
  let search;
  try {
    search = await hybridSearch(
      deps.client,
      deps.embedder,
      deps.embedPricing,
      meter.budget,
      question,
      {
        ...deps.retrieval,
        corpus: deps.corpus,
        k: deps.k,
        signal,
      },
    );
  } catch (err) {
    if (err instanceof CorpusNotReadyError) {
      throw new AnswerError("corpus_not_ready", err.message, { cause: err });
    }
    if (isPassThrough(err)) throw err;
    throw new AnswerError("database_error", "Retrieval failed", { cause: err });
  }
  signal?.throwIfAborted();

  const sources = toSources(deps.adjustHits ? deps.adjustHits(search.hits) : search.hits);
  return generateAnswer(
    question,
    sources,
    deps,
    {
      started,
      protocol,
      meter,
      retrieval: {
        timings: search.timings,
        queryTokens: search.queryTokens,
        queryEmbeddingTokens: search.queryEmbeddingTokens,
        queryEmbeddingUsd: costUsd(deps.embedPricing, search.queryEmbeddingTokens),
      },
    },
    { signal, onProgress },
  );
}

/**
 * The answer path after retrieval, for diagnostics that reuse a stored answer's exact passages:
 * the same prompt, generation, accounting and validation as answerQuestion, with no retrieval and
 * no query embedding (their timings and costs are zero). Nothing is saved anywhere.
 */
export async function answerFromSources(
  question: string,
  sources: Source[],
  deps: GenerationDeps,
  options: { signal?: AbortSignal; onProgress?: (event: AnswerProgress) => void } = {},
): Promise<AnswerOutcome> {
  const { signal, onProgress = () => {} } = options;
  signal?.throwIfAborted();
  deps.chat.preflight?.("count");
  return generateAnswer(
    question,
    sources,
    deps,
    {
      started: performance.now(),
      protocol: answerProtocolFor(deps.chat),
      meter: meterBudget(deps.budget),
      retrieval: {
        timings: { embedMs: 0, vectorMs: 0, ftsMs: 0, fuseMs: 0, totalMs: 0 },
        queryTokens: 0,
        queryEmbeddingTokens: 0,
        queryEmbeddingUsd: 0,
      },
    },
    { signal, onProgress },
  );
}

/** What generation needs from AnswerDeps. */
type GenerationDeps = Pick<AnswerDeps, "chat" | "priceOf" | "budget" | "retryBackoffMs">;

/** The request so far: when it started, its metered budget, and what retrieval did and cost. */
interface GenerationRun {
  started: number;
  protocol: AnswerProtocol;
  meter: ReturnType<typeof meterBudget>;
  retrieval: {
    timings: SearchTimings;
    queryTokens: number;
    queryEmbeddingTokens: number;
    queryEmbeddingUsd: number;
  };
}

/** Prompt, model answer and citation check over the given sources: answerQuestion after retrieval. */
async function generateAnswer(
  question: string,
  sources: Source[],
  deps: GenerationDeps,
  run: GenerationRun,
  options: { signal?: AbortSignal; onProgress: (event: AnswerProgress) => void },
): Promise<AnswerOutcome> {
  const { signal, onProgress } = options;
  const { started, protocol, meter, retrieval } = run;
  const budget = meter.budget;
  const backoff = deps.retryBackoffMs ? { backoffMs: deps.retryBackoffMs } : {};
  onProgress({ type: "sources", sources });
  // Every protocol but a control delivers all retrieved sources: the same array, unchanged.
  const { delivered, withheld } = deliveredSources(protocol, sources);
  const queryEmbeddingUsd = retrieval.queryEmbeddingUsd;
  const base = {
    sources,
    ...(protocol.contextDelivery && {
      delivery: {
        protocol: protocol.id,
        withheldTopRanked: protocol.contextDelivery.withholdTopRanked,
        deliveredIds: delivered.map((s) => s.id),
        withheldIds: withheld.map((s) => s.id),
      },
    }),
    model: { requested: deps.chat.model, servedBy: null, fallbackUsed: false },
    usage: {
      queryTokensEstimated: retrieval.queryTokens,
      queryEmbeddingTokens: retrieval.queryEmbeddingTokens,
      countedInputTokens: null,
      chat: [],
    },
  };
  if (delivered.length === 0) {
    return {
      ...base,
      kind: "refusal",
      text: REFUSAL_TEXT,
      refusalReason: "no_sources",
      check: null,
      rawText: null,
      stopReason: null,
      refusalCategory: null,
      timings: {
        retrieval: retrieval.timings,
        countMs: 0,
        generationMs: 0,
        validationMs: 0,
        totalMs: performance.now() - started,
      },
      costUsd: { answer: 0, queryEmbedding: queryEmbeddingUsd, reservation: 0 },
      spend: { countedUsd: meter.countedUsd(), calls: meter.calls },
    };
  }

  const request = {
    system: protocol.system,
    userMessage: buildUserMessage(question, delivered),
    ...(protocol.schema && { outputSchema: protocol.schema }),
    signal,
  };
  onProgress({ type: "status", phase: "generating" });

  const { result, countedInputTokens, reservation, countMs, generationMs } = await budgetedChatCall(
    deps.chat,
    request,
    {
      budget,
      priceOf: deps.priceOf,
      label: "answer",
      signal,
      ...backoff,
      onPhase: (phase) => onProgress({ type: "status", phase }),
    },
  );

  if (result.stopReason === "max_tokens") {
    throw new AnswerError("answer_incomplete", "The answer hit the output-token limit");
  }

  onProgress({ type: "status", phase: "validating" });
  const t = performance.now();
  // Only what the prompt delivered can be cited: a withheld source's id counts as forged.
  const ids = delivered.map((s) => s.id);
  // What the citation check reads. A structured reply is decoded and rendered first; one that
  // fails the format check leaves nothing to read. A declined reply isn't decoded at all.
  let answerText: string | null = result.text;
  let structured: StructuredRecord | undefined;
  if (protocol.schema) {
    const declined = result.stopReason === "refusal";
    const decoded = declined ? null : decodeAnswer(result.text, ids, protocol);
    answerText = decoded?.ok ? decoded.text : null;
    structured = {
      protocol: protocol.id,
      providerText: result.text,
      problems: decoded && !decoded.ok ? decoded.problems : [],
    };
  }
  const check = checkCitations(answerText ?? "", ids, protocol.sentencePolicy);
  const validationMs = performance.now() - t;

  const common = {
    ...base,
    rawText: answerText,
    ...(structured && { structured }),
    stopReason: result.stopReason,
    refusalCategory: result.refusalCategory,
    model: {
      requested: deps.chat.model,
      servedBy: result.servedBy,
      fallbackUsed: result.usage.some((u) => u.kind === "fallback_message"),
    },
    usage: { ...base.usage, countedInputTokens, chat: result.usage },
    costUsd: {
      answer: chatCostUsd(result.usage, deps.priceOf),
      queryEmbedding: queryEmbeddingUsd,
      reservation,
    },
    spend: { countedUsd: meter.countedUsd(), calls: meter.calls },
  };

  const timings = {
    retrieval: retrieval.timings,
    countMs,
    generationMs,
    validationMs,
    totalMs: performance.now() - started,
  };

  if (result.stopReason === "refusal") {
    return {
      ...common,
      kind: "refusal",
      text: DECLINED_TEXT,
      refusalReason: "model_declined",
      check,
      timings,
    };
  }
  if (!check.ok || structured?.problems.length) {
    return {
      ...common,
      kind: "refusal",
      text: REFUSAL_TEXT,
      refusalReason: "validation_failed",
      check,
      timings,
    };
  }
  if (check.isRefusal) {
    return {
      ...common,
      kind: "refusal",
      text: REFUSAL_TEXT,
      refusalReason: "insufficient_evidence",
      check,
      timings,
    };
  }
  return {
    ...common,
    kind: "answer",
    text: (answerText ?? "").trim(),
    refusalReason: null,
    check,
    timings,
  };
}
