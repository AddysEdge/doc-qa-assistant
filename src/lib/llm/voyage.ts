import type { Embedder } from "./embedder";
import {
  cancellationError,
  NotDispatchedAbortError,
  ProviderError,
  ProviderResponseError,
  ProviderTimeoutError,
} from "./errors";

const VOYAGE_URL = "https://api.voyageai.com/v1/embeddings";

// Voyage prepends a prompt when input_type is set, and doesn't document whether that prompt is
// billed. The bound assumes it is, and uses the longer of the two.
const LONGEST_INPUT_TYPE_PROMPT = "Represent the query for retrieving supporting documents: ";
// Room for special tokens the server might add. The tokenizer itself adds none.
const SPECIAL_TOKEN_ALLOWANCE = 8;
const utf8 = new TextEncoder();

/**
 * Upper bound on the tokens Voyage can bill for one text, without running its tokenizer.
 * voyage-4's tokenizer (tokenizer.json at huggingface.co/voyageai/voyage-4, checked 2026-10-17)
 * is byte-level BPE after NFC normalization, with no template tokens. Every byte-level BPE token
 * covers at least one byte of the normalized UTF-8 text, so a text can't produce more tokens
 * than it has bytes. Normalize first: NFC can make some text longer.
 */
export function voyageTokenUpperBound(text: string): number {
  const normalized = (LONGEST_INPUT_TYPE_PROMPT + text).normalize("NFC");
  return utf8.encode(normalized).length + SPECIAL_TOKEN_ALLOWANCE;
}

interface VoyageResponse {
  data: { embedding: number[]; index: number }[];
  model: string;
  usage: { total_tokens: number };
}

export interface VoyageOptions {
  apiKey: string;
  model: string;
  dims: number;
  /** Injected in tests; defaults to the global fetch. */
  fetchFn?: typeof fetch;
  timeoutMs?: number;
}

/**
 * Calls Voyage's REST API directly with fetch: one request per call and no automatic retries,
 * so every attempt goes through the spend guard.
 */
export function createVoyageEmbedder(options: VoyageOptions): Embedder {
  const { apiKey, model, dims, fetchFn = fetch, timeoutMs = 60_000 } = options;
  return {
    model,
    dims,
    tokenUpperBound: voyageTokenUpperBound,
    async embed(texts, inputType, options) {
      const caller = options?.signal;
      // Cancelled before the call (say, during a cache lookup), nothing is sent: marked not
      // dispatched, so it costs $0. Nothing is awaited between this check and fetch.
      if (caller?.aborted) throw new NotDispatchedAbortError(caller);
      const deadline = AbortSignal.timeout(timeoutMs);
      // The caller's cancellation or our deadline, which win over whatever error they caused.
      // Reading the body can stall after the headers, so the body reads get this mapping too.
      const abortError = (err: unknown): Error | null => {
        if (caller?.aborted) return cancellationError(caller); // cancelled: not a provider failure
        if (deadline.aborted) {
          return new ProviderTimeoutError(`Voyage did not respond within ${timeoutMs} ms`, {
            cause: err,
          });
        }
        return null;
      };
      let response: Response;
      try {
        response = await fetchFn(VOYAGE_URL, {
          method: "POST",
          headers: { Authorization: `Bearer ${apiKey}`, "Content-Type": "application/json" },
          body: JSON.stringify({
            input: texts,
            model,
            input_type: inputType,
            output_dimension: dims,
            truncation: false, // fail loudly instead of silently embedding a cut-off text
          }),
          signal: caller ? AbortSignal.any([caller, deadline]) : deadline,
        });
      } catch (err) {
        throw (
          abortError(err) ??
          new ProviderError("Voyage request failed before a response", undefined, true, {
            cause: err,
          })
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
            new ProviderError(`Voyage returned ${response.status}`, response.status, retryable, {
              cause: err,
            })
          );
        }
        throw new ProviderError(
          `Voyage returned ${response.status}: ${detail}`,
          response.status,
          retryable,
        );
      }

      let body: VoyageResponse;
      try {
        body = (await response.json()) as VoyageResponse;
      } catch (err) {
        throw (
          abortError(err) ??
          new ProviderResponseError("Voyage's response couldn't be read", { cause: err })
        );
      }
      const vectors = [...body.data].sort((a, b) => a.index - b.index).map((d) => d.embedding);
      if (vectors.length !== texts.length) {
        throw new ProviderError(
          `Voyage returned ${vectors.length} vectors for ${texts.length} texts`,
          response.status,
          false,
        );
      }
      const wrongSize = vectors.find((v) => v.length !== dims);
      if (wrongSize) {
        throw new ProviderError(
          `Voyage returned a ${wrongSize.length}-dim vector, expected ${dims}`,
          response.status,
          false,
        );
      }
      const totalTokens = body.usage?.total_tokens;
      if (!Number.isSafeInteger(totalTokens) || totalTokens < 0) {
        throw new ProviderError(
          `Voyage returned invalid usage: ${JSON.stringify(body.usage)}`,
          response.status,
          false,
        );
      }
      return { vectors, totalTokens };
    },
  };
}
