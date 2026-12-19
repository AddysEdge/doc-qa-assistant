import Anthropic from "@anthropic-ai/sdk";
import type { BetaMessage } from "@anthropic-ai/sdk/resources/beta/messages/messages";
import type { ChatModel, ChatResult, ChatUsageEntry } from "./chat";
import {
  cancellationError,
  ProviderError,
  ProviderResponseError,
  ProviderTimeoutError,
} from "./errors";

// The array form of server-side refusal fallbacks needs exactly this beta header.
const FALLBACK_BETA = "server-side-fallback-2026-06-01";

export type Effort = "low" | "medium" | "high" | "xhigh" | "max";

export interface AnthropicChatOptions {
  apiKey: string;
  model: string;
  /** Re-runs a safety-classifier refusal on this model in the same call. null turns it off. */
  fallbackModel: string | null;
  maxTokens: number;
  effort: Effort;
  timeoutMs: number;
  /** Injected in tests; defaults to the global fetch. */
  fetchFn?: typeof fetch;
}

/** Maps SDK errors onto our own: cancellation stays as is, everything else becomes a ProviderError. */
export function toProviderError(err: unknown): unknown {
  if (err instanceof Anthropic.APIUserAbortError) return err;
  if (err instanceof Anthropic.APIConnectionTimeoutError) {
    return new ProviderTimeoutError("Anthropic did not respond in time", { cause: err });
  }
  if (err instanceof Anthropic.APIConnectionError) {
    return new ProviderError("Could not reach Anthropic", undefined, true, { cause: err });
  }
  if (err instanceof Anthropic.APIError) {
    const status = err.status;
    const retryable = status === 429 || (status !== undefined && status >= 500); // 529 = overloaded
    return new ProviderError(`Anthropic returned ${status}: ${err.message}`, status, retryable, {
      cause: err,
    });
  }
  return err;
}

/**
 * One usage entry per attempt. usage.iterations is per-attempt when a fallback ran.
 * Input and output counts are required: a missing one becomes NaN, never 0, so accountingProblem
 * rejects it instead of the call looking free. Only the cache counts are optional (absent means
 * no caching), and accountingProblem still checks them when they're present.
 */
export function usageEntries(message: BetaMessage, requestedModel: string): ChatUsageEntry[] {
  const iterations = message.usage.iterations ?? [];
  const entries = iterations.length > 0 ? iterations : [{ ...message.usage, type: "message" }];
  return entries.map((it) => {
    const usage = it as {
      type: string;
      model?: string | null;
      input_tokens?: number | null;
      output_tokens?: number | null;
      cache_creation_input_tokens?: number | null;
      cache_read_input_tokens?: number | null;
    };
    return {
      kind: usage.type,
      model: usage.model ?? (iterations.length > 0 ? requestedModel : message.model),
      inputTokens: usage.input_tokens ?? Number.NaN,
      outputTokens: usage.output_tokens ?? Number.NaN,
      cacheCreationInputTokens: usage.cache_creation_input_tokens ?? 0,
      cacheReadInputTokens: usage.cache_read_input_tokens ?? 0,
    };
  });
}

export function toChatResult(message: BetaMessage, requestedModel: string): ChatResult {
  return {
    text: message.content
      .filter((block) => block.type === "text")
      .map((block) => block.text)
      .join(""),
    stopReason: message.stop_reason,
    refusalCategory: message.stop_details?.category ?? null,
    servedBy: message.model,
    blocks: message.content.map((block) => block.type),
    usage: usageEntries(message, requestedModel),
  };
}

export function createAnthropicChatModel(options: AnthropicChatOptions): ChatModel {
  const { model, fallbackModel, maxTokens, effort, timeoutMs } = options;
  // maxRetries: 0, because retries happen in callWithBudget, where each one reserves its cost.
  const client = new Anthropic({
    apiKey: options.apiKey,
    maxRetries: 0,
    timeout: timeoutMs,
    ...(options.fetchFn && { fetch: options.fetchFn }),
  });
  const fallback = fallbackModel
    ? { betas: [FALLBACK_BETA], fallbacks: [{ model: fallbackModel, max_tokens: maxTokens }] }
    : {};
  // Thinking is on by default (adaptive) for Opus 5.5, Sonnet 5.5 and Haiku 5.5; effort is the
  // documented control for it on all three. No temperature: current Claude models reject
  // sampling parameters.
  const settings = {
    model,
    max_tokens: maxTokens,
    output_config: { effort },
    thinking: "omitted (adaptive by default)",
    ...fallback,
    sdkMaxRetries: 0,
    timeoutMs,
  };

  // A request's schema goes in output_config.format (structured outputs), on the count too, so
  // the count includes the format instructions Anthropic adds to the prompt. A plain schema, not
  // an SDK parse helper: the SDK then never parses the reply, so malformed JSON comes back as
  // text for the answer path to reject, not as an error that hides a billed response.
  const format = (schema: Record<string, unknown> | undefined) =>
    schema ? { format: { type: "json_schema" as const, schema } } : {};

  return {
    model,
    fallbackModel,
    maxTokens,
    settings,
    structuredOutput: true,

    async countInputTokens({ system, userMessage, outputSchema, signal }) {
      try {
        const result = await client.messages.countTokens(
          {
            model,
            system,
            messages: [{ role: "user", content: userMessage }],
            ...(outputSchema && { output_config: format(outputSchema) }),
          },
          { signal },
        );
        return result.input_tokens;
      } catch (err) {
        if (signal?.aborted) throw cancellationError(signal); // the caller cancelled: not a provider failure
        throw toProviderError(err);
      }
    },

    async generate({ system, userMessage, outputSchema, signal }, onPhase) {
      // Our own deadline covers the whole stream, not just the wait for the first byte.
      const deadline = AbortSignal.timeout(timeoutMs);
      const combined = signal ? AbortSignal.any([signal, deadline]) : deadline;
      let accepted = false; // Anthropic answered 2xx and started streaming
      try {
        const stream = client.beta.messages.stream(
          {
            model,
            max_tokens: maxTokens,
            system,
            messages: [{ role: "user", content: userMessage }],
            output_config: { effort, ...format(outputSchema) },
            ...fallback,
          },
          { signal: combined },
        );
        stream.on("connect", () => (accepted = true));
        stream.on("streamEvent", (event) => {
          if (event.type !== "content_block_start") return;
          const type = event.content_block.type;
          if (type === "thinking" || type === "redacted_thinking") onPhase?.("thinking");
          else if (type === "text") onPhase?.("writing");
        });
        return toChatResult(await stream.finalMessage(), model);
      } catch (err) {
        if (signal?.aborted) throw cancellationError(signal); // the caller cancelled: not a provider failure
        if (deadline.aborted) {
          throw new ProviderTimeoutError(`Anthropic did not finish within ${timeoutMs} ms`, {
            cause: err,
          });
        }
        // The SDK crashes on some malformed responses (a message_delta without usage, say) and
        // wraps that the same way as a dropped connection. Either way the call was accepted and
        // its cost is unknown, so fail closed. Error events from the API stay ProviderErrors.
        if (accepted && !(err instanceof Anthropic.APIError)) {
          throw new ProviderResponseError(
            `Anthropic's response couldn't be read: ${err instanceof Error ? err.message : String(err)}`,
            { cause: err },
          );
        }
        throw toProviderError(err);
      }
    },
  };
}
