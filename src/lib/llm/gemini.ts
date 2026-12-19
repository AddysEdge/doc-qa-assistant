import type { ChatModel, ChatResult, ChatUsageEntry } from "./chat";
import {
  cancellationError,
  NotDispatchedAbortError,
  ProviderError,
  ProviderResponseError,
  ProviderTimeoutError,
} from "./errors";

const API_BASE = "https://generativelanguage.googleapis.com/v1beta/models";

/** Gemini 4 Argon accepts these three; Argon rejects "minimal". */
export type ThinkingLevel = "low" | "medium" | "high";

/**
 * Google documents maxOutputTokens as a hard ceiling on thinking plus visible output, but
 * developers report thinking overshooting it by about 2x on Flash models (Google AI Developers
 * Forum, September 2026, unanswered). So each attempt reserves twice the cap. That's an estimate,
 * not a guarantee: a bigger overrun is recorded and stops the budget.
 */
export const OUTPUT_OVERSHOOT_FACTOR = 2;

export interface GeminiChatOptions {
  apiKey: string;
  model: string;
  maxTokens: number;
  thinkingLevel: ThinkingLevel;
  timeoutMs: number;
  /** "application/json" makes the model reply with JSON only (the eval judge uses it). */
  responseMimeType?: "application/json";
  /** Injected in tests; defaults to the global fetch. */
  fetchFn?: typeof fetch;
}

/** The parts of a generateContent response this app reads. Everything is optional on the wire. */
export interface GeminiResponse {
  candidates?: {
    content?: { parts?: { text?: unknown; thought?: unknown }[] };
    finishReason?: string;
  }[];
  promptFeedback?: { blockReason?: string };
  usageMetadata?: Record<string, unknown>;
  modelVersion?: string;
}

/** A count that's present must be a whole, non-negative number (else NaN); `absent` otherwise. */
const count = (value: unknown, absent: number) =>
  value === undefined || value === null
    ? absent
    : Number.isSafeInteger(value) && (value as number) >= 0
      ? (value as number)
      : Number.NaN;

/**
 * Usage for one generateContent call, in the shape the pricing code expects.
 * - promptTokenCount and totalTokenCount are required: a missing one becomes NaN, never 0, so
 *   accountingProblem rejects the response.
 * - promptTokenCount includes cached tokens, so the cached part is split out at its own rate.
 * - Output is billed as response plus thoughts. It's derived from totalTokenCount (prompt +
 *   tool-use prompt + thoughts + candidates), which still covers thoughts if a per-part count is
 *   missing. If the per-part counts add up to more, the larger number is used.
 */
export function geminiUsage(response: GeminiResponse, model: string): ChatUsageEntry {
  const u = response.usageMetadata ?? {};
  const prompt = count(u.promptTokenCount, Number.NaN);
  const total = count(u.totalTokenCount, Number.NaN);
  const cached = count(u.cachedContentTokenCount, 0);
  const toolUse = count(u.toolUsePromptTokenCount, 0);
  const parts = count(u.candidatesTokenCount, 0) + count(u.thoughtsTokenCount, 0);
  const fromTotal = total - prompt - toolUse; // negative means the counts don't add up
  return {
    kind: "message",
    model,
    inputTokens: prompt + toolUse - cached, // negative if cached > prompt: rejected
    outputTokens: fromTotal < 0 ? Number.NaN : Math.max(fromTotal, parts),
    cacheCreationInputTokens: 0,
    cacheReadInputTokens: cached,
  };
}

/** An optional list field: absent is empty, anything but an array is a malformed response. */
function list<T>(value: T[] | undefined, field: string): T[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) throw new Error(`${field} is not a list`);
  return value;
}

/**
 * Only STOP is a normal end. MAX_TOKENS and CONTINUATION mean the answer is incomplete. Anything
 * else (SAFETY, RECITATION, BLOCKLIST, OTHER, ...) counts as a decline, so text from an abnormal
 * stop is never served. A malformed shape throws (the caller fails closed).
 */
export function toChatResult(response: GeminiResponse, model: string): ChatResult {
  const servedBy = response.modelVersion ?? model;
  const candidate = list(response.candidates, "candidates")[0];
  const text = list(candidate?.content?.parts, "parts")
    .filter((part) => part.thought !== true && typeof part.text === "string")
    .map((part) => part.text as string)
    .join("");
  const blocked = response.promptFeedback?.blockReason;
  const finish = candidate?.finishReason;
  let stopReason = "refusal";
  let refusalCategory: string | null = null;
  if (blocked) refusalCategory = blocked;
  else if (finish === "STOP") stopReason = "end_turn";
  else if (finish === "MAX_TOKENS" || finish === "CONTINUATION") stopReason = "max_tokens";
  else refusalCategory = finish ?? (candidate ? "NO_FINISH_REASON" : "NO_CANDIDATES");
  return { text, stopReason, refusalCategory, servedBy, usage: [geminiUsage(response, servedBy)] };
}

/**
 * Gemini's JSON-schema output isn't wired or verified here, so this model has no
 * `structuredOutput` and answers use the markdown protocol. A schema reaching it anyway is a bug:
 * refused before anything is sent.
 */
function refuseSchema(schema: Record<string, unknown> | undefined) {
  if (schema) throw new Error("The Gemini model doesn't take an output schema; nothing was sent");
}

/**
 * Calls Gemini's generateContent REST API directly with fetch: one request per call and no
 * automatic retries, so every attempt goes through the spend guard. Non-streaming, so there are
 * no thinking/writing phase events.
 */
export function createGeminiChatModel(options: GeminiChatOptions): ChatModel {
  const { apiKey, model, maxTokens, thinkingLevel, timeoutMs, fetchFn = fetch } = options;
  const generationConfig = {
    maxOutputTokens: maxTokens,
    thinkingConfig: { thinkingLevel },
    ...(options.responseMimeType && { responseMimeType: options.responseMimeType }),
  };
  const prompt = (system: string, userMessage: string) => ({
    systemInstruction: { parts: [{ text: system }] },
    contents: [{ role: "user", parts: [{ text: userMessage }] }],
  });

  /** POSTs JSON. Our deadline and the caller's cancellation cover the body read too. */
  async function post(method: string, body: unknown, signal?: AbortSignal): Promise<unknown> {
    // The last check before the call, with nothing awaited between it and fetch: cancelled
    // here, nothing is sent, so it's marked not dispatched. From fetch on, it counts as sent.
    if (signal?.aborted) throw new NotDispatchedAbortError(signal);
    const deadline = AbortSignal.timeout(timeoutMs);
    // The caller's cancellation or our deadline, which win over whatever error they caused.
    const abortError = (err: unknown): Error | null => {
      if (signal?.aborted) return cancellationError(signal); // cancelled: not a provider failure
      if (deadline.aborted) {
        return new ProviderTimeoutError(`Gemini did not finish within ${timeoutMs} ms`, {
          cause: err,
        });
      }
      return null;
    };
    let response: Response;
    try {
      // The key goes in a header, never the URL, so it can't end up in logs of request URLs.
      response = await fetchFn(`${API_BASE}/${model}:${method}`, {
        method: "POST",
        headers: { "x-goog-api-key": apiKey, "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: signal ? AbortSignal.any([signal, deadline]) : deadline,
      });
    } catch (err) {
      throw (
        abortError(err) ??
        new ProviderError("Could not reach Gemini", undefined, true, { cause: err })
      );
    }
    if (!response.ok) {
      const retryable = response.status === 429 || response.status >= 500;
      let detail: string;
      try {
        detail = (await response.text()).slice(0, 300);
      } catch (err) {
        throw (
          abortError(err) ??
          new ProviderError(`Gemini returned ${response.status}`, response.status, retryable, {
            cause: err,
          })
        );
      }
      throw new ProviderError(
        `Gemini returned ${response.status}: ${detail}`,
        response.status,
        retryable,
      );
    }
    try {
      const json: unknown = await response.json();
      if (typeof json !== "object" || json === null) throw new Error("not a JSON object");
      return json;
    } catch (err) {
      throw (
        abortError(err) ??
        new ProviderResponseError("Gemini's response couldn't be read", { cause: err })
      );
    }
  }

  return {
    model,
    fallbackModel: null, // Gemini has no server-side refusal fallback
    maxTokens,
    reservedOutputTokens: maxTokens * OUTPUT_OVERSHOOT_FACTOR,
    settings: {
      provider: "gemini",
      api: "generateContent (v1beta)",
      model,
      generationConfig,
      reservedOutputTokens: maxTokens * OUTPUT_OVERSHOOT_FACTOR,
      sampling: "omitted (Gemini 4 ignores temperature, topP and topK)",
      timeoutMs,
    },

    async countInputTokens({ system, userMessage, outputSchema, signal }) {
      refuseSchema(outputSchema);
      // generateContentRequest, not bare contents, so the system instruction is counted too.
      const body = await post(
        "countTokens",
        { generateContentRequest: { model: `models/${model}`, ...prompt(system, userMessage) } },
        signal,
      );
      return (body as { totalTokens?: unknown }).totalTokens as number; // checked by the caller
    },

    async generate({ system, userMessage, outputSchema, signal }) {
      refuseSchema(outputSchema);
      const body = await post(
        "generateContent",
        { ...prompt(system, userMessage), generationConfig },
        signal,
      );
      try {
        return toChatResult(body as GeminiResponse, model);
      } catch (err) {
        // Gemini accepted the call, so it may be billed, but we can't tell for what: fail closed.
        throw new ProviderResponseError("Gemini's response couldn't be interpreted", {
          cause: err,
        });
      }
    },
  };
}
