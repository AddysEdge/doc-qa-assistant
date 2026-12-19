// Pacing for uncached embedding requests: spaced to a requests-per-minute limit, longer after a
// 429, cancellable at $0 while waiting, and transparent to cache keys. A fake clock; no network.
import { describe, expect, it } from "vitest";
import { callWithBudget, SpendGuard } from "../../src/lib/cost/spend-guard";
import type { Embedder } from "../../src/lib/llm/embedder";
import { NotDispatchedAbortError, ProviderError } from "../../src/lib/llm/errors";
import { pacedEmbedder, VOYAGE_REDUCED_PACING } from "../../src/lib/llm/paced-embedder";
import { createFakeEmbedder } from "../helpers/fake-embedder";

const PACING = { minIntervalMs: 21_000, cooldownMs: 65_000 };

function fakeClock({ early = 0 } = {}) {
  let t = 0;
  let firstSleep = true;
  const waits: number[] = [];
  return {
    waits,
    now: () => t,
    advance: (ms: number) => {
      t += ms;
    },
    // `early` makes the first timer fire that many ms before it was due, as setTimeout can.
    sleep: async (ms: number, signal?: AbortSignal) => {
      signal?.throwIfAborted();
      waits.push(ms);
      t += firstSleep ? ms - early : ms;
      firstSleep = false;
    },
  };
}

/** A fake provider that records when each request started, and can fail chosen attempts. */
function provider(
  clock: { now: () => number },
  fail: (attempt: number) => Error | null = () => null,
) {
  const starts: number[] = [];
  const { embedder } = createFakeEmbedder("fake-hash-v1");
  const inner: Embedder = {
    ...embedder,
    async embed(texts, inputType, options) {
      starts.push(clock.now());
      const err = fail(starts.length);
      if (err) throw err;
      return embedder.embed(texts, inputType, options);
    },
  };
  return { inner, starts };
}

const rateLimited = () => new ProviderError("Voyage returned 429: rate limit", 429, true);

describe("pacedEmbedder", () => {
  it("starts each request at least minIntervalMs after the previous start", async () => {
    const clock = fakeClock();
    const { inner, starts } = provider(clock);
    const paced = pacedEmbedder(inner, PACING, clock);
    await paced.embed(["a"], "query");
    clock.advance(5_000); // the work between two queries
    await paced.embed(["b"], "query");
    clock.advance(30_000); // longer than the interval: no wait
    await paced.embed(["c"], "query");
    expect(starts).toEqual([0, 21_000, 51_000]);
    expect(clock.waits).toEqual([16_000]);
  });

  it("waits the cooldown after a 429, but only the interval after other failures", async () => {
    const clock = fakeClock();
    const { inner, starts } = provider(clock, (n) =>
      n === 1
        ? rateLimited()
        : n === 2
          ? new ProviderError("Voyage returned 503", 503, true)
          : null,
    );
    const paced = pacedEmbedder(inner, PACING, clock);
    await expect(paced.embed(["a"], "query")).rejects.toMatchObject({ status: 429 });
    await expect(paced.embed(["a"], "query")).rejects.toMatchObject({ status: 503 });
    await paced.embed(["a"], "query");
    expect(starts).toEqual([0, 65_000, 86_000]);
  });

  it("waits again when a timer fires early, so no request starts before its slot", async () => {
    const clock = fakeClock({ early: 3 });
    const { inner, starts } = provider(clock);
    const paced = pacedEmbedder(inner, PACING, clock);
    await paced.embed(["a"], "query");
    await paced.embed(["b"], "query");
    expect(clock.waits).toEqual([21_000, 3]);
    expect(starts).toEqual([0, 21_000]);
  });

  it("paces a retry through the spend guard and keeps reserve-then-settle accounting", async () => {
    const clock = fakeClock();
    const { inner, starts } = provider(clock, (n) => (n === 1 ? rateLimited() : null));
    const paced = pacedEmbedder(inner, PACING, clock);
    const guard = new SpendGuard(1);
    const vector = await callWithBudget(
      guard,
      { label: "embed query", worstCaseUsd: 0.001, backoffMs: () => 0, sleep: clock.sleep },
      async () => ({ value: (await paced.embed(["q"], "query")).vectors[0], actualUsd: 0.000002 }),
    );
    expect(vector).toHaveLength(1024);
    expect(starts).toEqual([0, 65_000]); // the retry waited out the 429's cooldown
    // The rejected attempt was sent, so it counts at its full reservation; the retry at its cost.
    expect(guard.spentUsd).toBeCloseTo(0.001002, 9);
    expect(guard.reservedUsd).toBe(0);
  });

  it("sends nothing when cancelled while waiting, and the guard settles that attempt at $0", async () => {
    const clock = fakeClock();
    const { inner, starts } = provider(clock);
    const controller = new AbortController();
    const paced = pacedEmbedder(inner, PACING, {
      now: clock.now,
      sleep: async (_ms, signal) => {
        controller.abort(new Error("client went away")); // cancelled during the wait
        signal?.throwIfAborted();
      },
    });
    await paced.embed(["first"], "query");
    const guard = new SpendGuard(1);
    const error = await callWithBudget(
      guard,
      { label: "embed query", worstCaseUsd: 0.001, signal: controller.signal },
      async () => ({
        value: await paced.embed(["second"], "query", { signal: controller.signal }),
        actualUsd: 0.000002,
      }),
    ).catch((e) => e);
    expect(error).toBeInstanceOf(Error);
    expect(starts).toEqual([0]); // the second request never went out
    expect(guard.spentUsd).toBe(0);
    expect(guard.reservedUsd).toBe(0);
    // And a request cancelled before it starts doesn't wait or reach the provider either.
    const early = await paced
      .embed(["third"], "query", { signal: controller.signal })
      .catch((e) => e);
    expect(early).toBeInstanceOf(NotDispatchedAbortError);
    expect(early).toMatchObject({ dispatched: false });
    expect(starts).toEqual([0]);
  });

  it("keeps the provider's model, dims and token bound, so cache keys and run ids don't change", () => {
    const { inner } = provider(fakeClock());
    const paced = pacedEmbedder(inner, PACING);
    expect([paced.model, paced.dims]).toEqual([inner.model, inner.dims]);
    expect(paced.tokenUpperBound("How do I add a column?")).toBe(
      inner.tokenUpperBound("How do I add a column?"),
    );
  });

  it("fits Voyage's reduced limit of 3 requests a minute", () => {
    expect(VOYAGE_REDUCED_PACING.minIntervalMs).toBeGreaterThanOrEqual(60_000 / 3);
    expect(VOYAGE_REDUCED_PACING.cooldownMs).toBeGreaterThanOrEqual(60_000);
  });
});
