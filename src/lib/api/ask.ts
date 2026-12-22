import { AnswerError, type AnswerOutcome, type AnswerProgress } from "../answer/answer";
import { DailyCapReachedError } from "../cost/ledger";
import { QuotaExhaustedError, QuotaUnverifiedError } from "../cost/quota";
import { BudgetExceededError, SpendGuardStoppedError, type MeteredCall } from "../cost/spend-guard";
import { ProviderError, ProviderTimeoutError } from "../llm/errors";
import { formatSse } from "../sse";
import {
  countAnswerAttempts,
  toDoneEvent,
  toPublicSource,
  type AnswerEvent,
  type ErrorCode,
  type ErrorEvent,
  type RefusalEvent,
} from "./events";

import { MAX_QUESTION_CHARS, MIN_QUESTION_CHARS } from "./limits";
import type { RateDecision } from "./rate-limit";
import { writeLogLine, type LogEntry } from "./request-log";

const MAX_BODY_BYTES = 16_384;

/** What one request counted against its budgets, call by call (list prices). */
export interface RequestSpend {
  countedUsd: number;
  calls: MeteredCall[];
}

export interface AskDeps {
  run(
    question: string,
    options: {
      signal: AbortSignal;
      onProgress: (event: AnswerProgress) => void;
      /** Called once the request's calls are settled, whether it succeeded or failed. */
      onSpend?: (spend: RequestSpend) => void;
    },
  ): Promise<AnswerOutcome>;
  /** Overall limit for one request, retrieval to validation. */
  deadlineMs: number;
}

const SSE_HEADERS = {
  "Content-Type": "text/event-stream; charset=utf-8",
  "Cache-Control": "no-cache, no-transform",
  Connection: "keep-alive",
  "X-Accel-Buffering": "no",
};

interface Rejection {
  status: number;
  code: string;
  message: string;
}

const reject = (status: number, code: string, message: string): Rejection => ({
  status,
  code,
  message,
});

const BODY_TOO_LARGE = reject(413, "body_too_large", "Request body is too large");

/**
 * The body as text, or null as soon as it passes MAX_BODY_BYTES. It counts the bytes that arrive,
 * so a missing or understated Content-Length can't get a larger body buffered.
 */
async function readBodyText(request: Request): Promise<string | null> {
  if (!request.body) return "";
  const reader = request.body.getReader();
  const decoder = new TextDecoder();
  let bytes = 0;
  let text = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return text + decoder.decode();
      bytes += value.byteLength;
      if (bytes > MAX_BODY_BYTES) {
        // Not awaited: cancelling can wait on the sender, and the rejection mustn't.
        reader.cancel().catch(() => {});
        return null;
      }
      text += decoder.decode(value, { stream: true });
    }
  } finally {
    reader.releaseLock();
  }
}

/** Reads and checks the request body. Returns the question or why it was rejected. */
async function readQuestion(request: Request): Promise<string | Rejection> {
  if (!(request.headers.get("content-type") ?? "").includes("application/json")) {
    return reject(415, "unsupported_media_type", 'Send JSON: {"question": "..."}');
  }
  // A declared size over the limit is refused before anything is read.
  if (Number(request.headers.get("content-length") ?? 0) > MAX_BODY_BYTES) return BODY_TOO_LARGE;
  let body: unknown;
  try {
    const text = await readBodyText(request);
    if (text === null) return BODY_TOO_LARGE;
    body = JSON.parse(text);
  } catch {
    return reject(400, "invalid_json", 'Body must be JSON: {"question": "..."}');
  }
  const raw =
    typeof body === "object" && body !== null
      ? (body as { question?: unknown }).question
      : undefined;
  if (typeof raw !== "string") return reject(400, "invalid_question", "question must be a string");
  const question = raw.trim();
  if (question.length < MIN_QUESTION_CHARS) {
    return reject(400, "question_too_short", `Ask at least ${MIN_QUESTION_CHARS} characters`);
  }
  if (question.length > MAX_QUESTION_CHARS) {
    return reject(
      400,
      "question_too_long",
      `Questions are limited to ${MAX_QUESTION_CHARS} characters`,
    );
  }
  return question;
}

/** Operational failures get their own codes, so they never look like evidence-based refusals. */
export function toErrorEvent(err: unknown, cancelled: boolean, timedOut: boolean): ErrorEvent {
  const event = (code: ErrorCode, message: string): ErrorEvent => ({ code, message });
  if (cancelled) return event("cancelled", "The request was cancelled");
  if (err instanceof Error && err.name === "BudgetNotApprovedError") {
    return event("budget_not_approved", "No spending budget is approved for answering questions");
  }
  if (err instanceof DailyCapReachedError) {
    return event(
      "daily_budget_exhausted",
      "The demo's budget for today is used up; it resets at midnight Pacific",
    );
  }
  if (err instanceof BudgetExceededError) {
    return event("budget_exhausted", "The spending cap for this request or budget is used up");
  }
  if (err instanceof SpendGuardStoppedError) {
    return event(
      "budget_stopped",
      "Spending is stopped until someone reviews the budget (a call cost more than it reserved, or its cost couldn't be determined)",
    );
  }
  if (err instanceof QuotaExhaustedError) {
    return event(
      "quota_exhausted",
      "The answer model's daily request quota is used up; it resets at midnight Pacific",
    );
  }
  if (err instanceof QuotaUnverifiedError) {
    return event(
      "quota_unverified",
      `The answer model's ${err.tier}-tier limits haven't been verified, so it isn't called`,
    );
  }
  if (err instanceof ProviderTimeoutError || timedOut) {
    return event(
      timedOut ? "deadline_exceeded" : "provider_timeout",
      "The model took too long to answer",
    );
  }
  if (err instanceof ProviderError) {
    return event(
      "provider_error",
      `The model provider failed${err.status ? ` (HTTP ${err.status})` : ""}`,
    );
  }
  if (err instanceof AnswerError) {
    const messages = {
      answer_incomplete: "The answer was cut off at the output limit, so it wasn't shown",
      prompt_too_large: "The question's sources are too long to price, so nothing was sent",
      accounting_error:
        "The answer's cost couldn't be determined, so it wasn't shown and spending is stopped",
      database_error: "The document database is unavailable",
      corpus_not_ready: "The documentation hasn't been ingested yet",
    } as const;
    return event(err.code, messages[err.code]);
  }
  return event("internal_error", "Something went wrong");
}

/** A failed request's spend for the log: what it counted, and how many answer calls it made. */
const spendSummary = (spend: RequestSpend | null) =>
  spend && {
    countedUsd: spend.countedUsd,
    answerAttempts: countAnswerAttempts(spend.calls),
    calls: spend.calls,
  };

export interface AskOptions {
  /** Defaults to one JSON line on stdout. */
  log?: (entry: LogEntry) => void;
  /** The per-IP limit for a valid question, checked before any provider is touched. */
  limit?: (request: Request) => RateDecision;
}

/**
 * POST /api/ask. Validates the body, then streams progress and the validated result as SSE.
 * getDeps runs only for a valid question, so a bad request never touches a provider; nor does
 * one over the rate limit. Every request, rejected or not, writes one log line, and its
 * X-Request-Id header names that line.
 */
export async function handleAsk(
  request: Request,
  getDeps: () => AskDeps,
  { log = writeLogLine, limit }: AskOptions = {},
): Promise<Response> {
  const requestId = crypto.randomUUID();
  const rejected = (r: Rejection, extra: Record<string, unknown> = {}, headers = {}) => {
    log({ requestId, status: r.status, outcome: "rejected", code: r.code, ...extra });
    return Response.json(
      { code: r.code, message: r.message },
      { status: r.status, headers: { "X-Request-Id": requestId, ...headers } },
    );
  };

  const question = await readQuestion(request);
  if (typeof question !== "string") return rejected(question);

  let deps: AskDeps;
  let decision: RateDecision;
  try {
    deps = getDeps();
    decision = limit?.(request) ?? { allowed: true };
  } catch (err) {
    const message = err instanceof Error ? err.message : "Not configured";
    return rejected(reject(503, "not_configured", message), { detail: message });
  }
  if (!decision.allowed) {
    const per = decision.window === "minute" ? "a minute" : "a day";
    return rejected(
      reject(
        429,
        "rate_limited",
        `Too many questions from your address in ${per}; try again in ${decision.retryAfterSeconds} s`,
      ),
      { window: decision.window, retryAfterSeconds: decision.retryAfterSeconds },
      { "Retry-After": String(decision.retryAfterSeconds) },
    );
  }

  const encoder = new TextEncoder();
  const cancel = new AbortController(); // the client disconnected or cancelled the stream
  const deadline = AbortSignal.timeout(deps.deadlineMs);
  const signal = AbortSignal.any([request.signal, cancel.signal, deadline]);

  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      let open = true;
      const send = (event: string, data: unknown) => {
        if (!open) return;
        try {
          controller.enqueue(encoder.encode(formatSse(event, data)));
        } catch {
          open = false; // the reader went away
        }
      };
      const started = performance.now();
      // When each stage began, ms after the request started: on a failure, it shows where.
      const phasesMs: Record<string, number> = {};
      let spend: RequestSpend | null = null;
      try {
        const outcome = await deps.run(question, {
          signal,
          onProgress: (event) => {
            if (event.type === "status") {
              phasesMs[event.phase] ??= Math.round(performance.now() - started);
              send("status", { phase: event.phase });
            } else {
              send("sources", { sources: event.sources.map(toPublicSource) });
            }
          },
          onSpend: (s) => (spend = s),
        });
        if (outcome.kind === "answer") {
          const answer: AnswerEvent = {
            text: outcome.text,
            citedIds: outcome.check?.citedIds ?? [],
          };
          send("answer", answer);
        } else {
          const refusal: RefusalEvent = { text: outcome.text, reason: outcome.refusalReason! };
          send("refusal", refusal);
        }
        const done = toDoneEvent(outcome);
        send("done", done);
        log({
          requestId,
          status: 200,
          outcome: outcome.kind,
          refused: outcome.kind === "refusal",
          refusalReason: outcome.refusalReason,
          questionChars: question.length,
          sources: outcome.sources.length,
          check: done.check,
          timingsMs: done.timingsMs,
          phasesMs,
          usage: done.usage,
          calls: done.calls,
          costUsd: done.costUsd,
          model: done.model,
        });
      } catch (err) {
        const cancelled = request.signal.aborted || cancel.signal.aborted;
        const event = toErrorEvent(err, cancelled, deadline.aborted && !cancelled);
        send("error", event);
        log({
          requestId,
          status: 200,
          outcome: "error",
          code: event.code,
          error: err instanceof Error ? err.name : typeof err,
          ...(err instanceof ProviderError && err.status && { providerStatus: err.status }),
          detail: err instanceof Error ? `${err.name}: ${err.message}` : String(err),
          questionChars: question.length,
          totalMs: Math.round(performance.now() - started),
          phasesMs,
          spend: spendSummary(spend),
        });
      } finally {
        if (open) controller.close();
      }
    },
    cancel() {
      cancel.abort();
    },
  });

  return new Response(stream, { headers: { ...SSE_HEADERS, "X-Request-Id": requestId } });
}
