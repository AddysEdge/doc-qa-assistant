import type { Embedder } from "./embedder";
import { NotDispatchedAbortError, ProviderError } from "./errors";

/** How to space an embedder's requests to fit a provider's requests-per-minute limit. */
export interface RequestPacing {
  /** Minimum time between the starts of two requests, retries included. */
  minIntervalMs: number;
  /** How long the next request waits after a rate-limit rejection (429). */
  cooldownMs: number;
}

// Voyage accounts without a payment method are limited to 3 requests and 10K tokens per minute
// (SPEC §4.8). A query is tens of tokens, so the request limit is the one that binds: one request
// every 21 s (20 s plus a second's margin), and 65 s after a 429, as ingestion waits.
export const VOYAGE_REDUCED_PACING: RequestPacing = { minIntervalMs: 21_000, cooldownMs: 65_000 };

export interface PacingClock {
  now: () => number;
  /** Must end early (reject) when `signal` aborts. */
  sleep: (ms: number, signal?: AbortSignal) => Promise<void>;
}

function abortableSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason);
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal!.reason);
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

const REAL_CLOCK: PacingClock = { now: () => performance.now(), sleep: abortableSleep };

/**
 * The same embedder, with its requests spaced to fit a requests-per-minute limit: each starts at
 * least `minIntervalMs` after the previous one, and after a 429 the next waits `cooldownMs`. Slots
 * are taken in call order, so callers in one process take turns; pacing doesn't span processes.
 *
 * A wait sends nothing. Cancelled while waiting, the request is marked not dispatched, so the
 * spend guard settles it at $0. Wrap it inside a cache, so cache hits never wait. Model and dims
 * pass through, which keeps cache keys and run identities unchanged.
 */
export function pacedEmbedder(
  embedder: Embedder,
  pacing: RequestPacing,
  clock: PacingClock = REAL_CLOCK,
): Embedder {
  let nextStart = Number.NEGATIVE_INFINITY;
  return {
    model: embedder.model,
    dims: embedder.dims,
    tokenUpperBound: (text) => embedder.tokenUpperBound(text),
    async embed(texts, inputType, options) {
      const signal = options?.signal;
      if (signal?.aborted) throw new NotDispatchedAbortError(signal);
      const startAt = Math.max(clock.now(), nextStart);
      nextStart = startAt + pacing.minIntervalMs;
      // A timer can fire early as the clock sees it, so wait again until the slot has come.
      for (let wait = startAt - clock.now(); wait > 0; wait = startAt - clock.now()) {
        try {
          await clock.sleep(wait, signal);
        } catch (err) {
          if (signal?.aborted) throw new NotDispatchedAbortError(signal);
          throw err;
        }
      }
      try {
        return await embedder.embed(texts, inputType, options);
      } catch (err) {
        if (err instanceof ProviderError && err.status === 429) {
          nextStart = Math.max(nextStart, clock.now() + pacing.cooldownMs);
        }
        throw err;
      }
    },
  };
}
