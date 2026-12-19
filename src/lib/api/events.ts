// The SSE contract for POST /api/ask, shared by the server and the browser.
//
//   status   { phase }                       any number, in order
//   sources  { sources }                     once, after retrieval
//   answer   { text, citedIds }              or refusal, at most once, only after validation
//   refusal  { text, reason }
//   done     DoneEvent                       after answer/refusal
//   error    { code, message }               instead of answer/refusal/done
//
// No event carries the model's raw output. `answer.text` is sent only after the citation check
// passed; `done` reports counts about the check, never the sentences that failed it.

import type { AnswerOutcome, AnswerPhase, RefusalReason } from "../answer/answer";
import type { Source } from "../answer/prompt";

export interface StatusEvent {
  phase: AnswerPhase;
}

export interface PublicSource {
  id: string;
  title: string;
  headingPath: string[];
  url: string;
  content: string;
}

export interface SourcesEvent {
  sources: PublicSource[];
}

export interface AnswerEvent {
  text: string;
  citedIds: string[];
}

export interface RefusalEvent {
  text: string;
  reason: RefusalReason;
}

export interface DoneEvent {
  check: {
    ok: boolean;
    failures: string[];
    citationCount: number;
    forgedIds: string[];
    uncitedSentenceCount: number;
    sentenceCount: number;
  } | null;
  /** The structured protocol's format check: its problem codes only, never the model's text. */
  format: { protocol: string; problems: string[] } | null;
  model: AnswerOutcome["model"];
  stopReason: string | null;
  timingsMs: {
    retrieval: number;
    embedQuery: number;
    vectorSearch: number;
    fullTextSearch: number;
    countTokens: number;
    generation: number;
    validation: number;
    total: number;
  };
  /** Tokens of the served answer (every attempt inside that response, e.g. a fallback). */
  usage: { inputTokens: number; outputTokens: number };
  calls: {
    /** Answer calls made, retries included. */
    answerAttempts: number;
    failedAnswerAttempts: number;
    /** Model attempts inside the served response: 2 when a refusal fallback ran. */
    servedIterations: number;
  };
  /**
   * List prices from provider-reported usage, never billed amounts (the app can't see those).
   * `answer` is the served answer alone. `requestCounted` is everything this request counted
   * against its budgets: the query embedding, the token count, and every answer attempt, with
   * failed or cancelled ones at their full reservation.
   */
  costUsd: { answer: number; queryEmbedding: number; requestCounted: number };
}

export type ErrorCode =
  | "budget_not_approved"
  | "budget_exhausted"
  | "daily_budget_exhausted"
  | "budget_stopped"
  | "provider_error"
  | "provider_timeout"
  | "answer_incomplete"
  | "accounting_error"
  | "prompt_too_large"
  | "corpus_not_ready"
  | "database_error"
  | "cancelled"
  | "deadline_exceeded"
  | "quota_exhausted"
  | "quota_unverified"
  | "internal_error";

export interface ErrorEvent {
  code: ErrorCode;
  message: string;
}

export function toPublicSource(source: Source): PublicSource {
  const { id, title, headingPath, url, content } = source;
  return { id, title, headingPath, url, content };
}

// Answer attempts are labelled "answer", "answer (retry 1)", …
const ANSWER_LABEL = /^answer(?: \(retry \d+\))?$/;

/** How many answer calls a request's metered spend contains, retries included. */
export const countAnswerAttempts = (calls: { label: string }[]) =>
  calls.filter((c) => ANSWER_LABEL.test(c.label)).length;

export function toDoneEvent(outcome: AnswerOutcome): DoneEvent {
  const { check, timings, usage } = outcome;
  const answerAttempts = countAnswerAttempts(outcome.spend.calls);
  return {
    check: check && {
      ok: check.ok,
      failures: check.failures,
      citationCount: check.citationCount,
      forgedIds: check.forgedIds,
      uncitedSentenceCount: check.uncitedSentences.length,
      sentenceCount: check.sentenceCount,
    },
    format: outcome.structured
      ? {
          protocol: outcome.structured.protocol,
          problems: outcome.structured.problems.map((p) => p.code),
        }
      : null,
    model: outcome.model,
    stopReason: outcome.stopReason,
    timingsMs: {
      retrieval: timings.retrieval.totalMs,
      embedQuery: timings.retrieval.embedMs,
      vectorSearch: timings.retrieval.vectorMs,
      fullTextSearch: timings.retrieval.ftsMs,
      countTokens: timings.countMs,
      generation: timings.generationMs,
      validation: timings.validationMs,
      total: timings.totalMs,
    },
    usage: {
      inputTokens: usage.chat.reduce((sum, u) => sum + u.inputTokens, 0),
      outputTokens: usage.chat.reduce((sum, u) => sum + u.outputTokens, 0),
    },
    calls: {
      answerAttempts: answerAttempts,
      // The outcome exists, so the last attempt succeeded; the earlier ones failed.
      failedAnswerAttempts: Math.max(0, answerAttempts - 1),
      servedIterations: usage.chat.length,
    },
    costUsd: {
      answer: outcome.costUsd.answer,
      queryEmbedding: outcome.costUsd.queryEmbedding,
      requestCounted: outcome.spend.countedUsd,
    },
  };
}
