// Regression tests from the M3 hardening pass (issues 3 and 6). Each one failed before its fix.
import { describe, expect, it, vi } from "vitest";
import {
  callWithBudget,
  SpendGuard,
  SpendGuardStoppedError,
  stackBudgets,
} from "../../src/lib/cost/spend-guard";
import { ProviderError, ProviderTimeoutError } from "../../src/lib/llm/errors";
import { createVoyageEmbedder } from "../../src/lib/llm/voyage";

const hangingFetch = () =>
  vi.fn<typeof fetch>(
    (_, init) =>
      new Promise((_, reject) =>
        init?.signal?.addEventListener("abort", () =>
          reject(new DOMException("aborted", "AbortError")),
        ),
      ),
  );

describe("issue 3: cancellation stops new paid attempts", () => {
  it("doesn't reserve or call when the signal is already aborted", async () => {
    const guard = new SpendGuard(1);
    const controller = new AbortController();
    controller.abort();
    const attempt = vi.fn();
    await expect(
      callWithBudget(guard, { label: "x", worstCaseUsd: 0.1, signal: controller.signal }, attempt),
    ).rejects.toThrow(/abort/i);
    expect(attempt).not.toHaveBeenCalled();
    expect(guard.reservedUsd + guard.spentUsd).toBe(0);
  });

  it("makes no retry after a cancellation during the backoff, and counts the failed attempt", async () => {
    const guard = new SpendGuard(1);
    const controller = new AbortController();
    const attempt = vi.fn().mockRejectedValue(new ProviderError("529", 529, true));
    const pending = callWithBudget(
      guard,
      { label: "x", worstCaseUsd: 0.1, signal: controller.signal, backoffMs: () => 10_000 },
      attempt,
    );
    await vi.waitFor(() => expect(attempt).toHaveBeenCalledTimes(1));
    controller.abort();
    await expect(pending).rejects.toThrow(/abort/i);
    expect(attempt).toHaveBeenCalledTimes(1);
    expect(guard.spentUsd).toBeCloseTo(0.1);
  }, 3000);

  it("passes the caller's signal to Voyage and reports a cancellation, not a retryable failure", async () => {
    const controller = new AbortController();
    const embedder = createVoyageEmbedder({
      apiKey: "k",
      model: "voyage-4",
      dims: 2,
      fetchFn: hangingFetch(),
    });
    const pending = embedder.embed(["t"], "query", { signal: controller.signal });
    controller.abort();
    const error = await pending.catch((e: unknown) => e);
    expect(error).not.toBeInstanceOf(ProviderError);
    expect((error as Error).name).toBe("AbortError");
  }, 2000);

  it("turns Voyage's own timeout into a ProviderTimeoutError, which isn't retried", async () => {
    const embedder = createVoyageEmbedder({
      apiKey: "k",
      model: "voyage-4",
      dims: 2,
      fetchFn: hangingFetch(),
      timeoutMs: 30,
    });
    const error = await embedder.embed(["t"], "query").catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ProviderTimeoutError);
    expect((error as ProviderTimeoutError).retryable).toBe(false);
  }, 2000);
});

describe("issue 6: stacked settlement", () => {
  it("settles the second budget when the first throws synchronously", async () => {
    const first = new SpendGuard(1);
    const second = new SpendGuard(1);
    const stacked = stackBudgets([first, second]);
    const reservation = await stacked.reserve(0.2, "answer");
    await expect(stacked.settle(reservation, Number.NaN)).rejects.toThrow(SpendGuardStoppedError);
    expect(first.reservedUsd).toBe(0);
    expect(second.reservedUsd).toBe(0);
    expect(second.stoppedReason).toMatch(/invalid cost/);
  });
});
