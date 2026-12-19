import { describe, expect, it, vi } from "vitest";
import {
  BudgetExceededError,
  callWithBudget,
  SpendGuard,
  SpendGuardStoppedError,
} from "../../src/lib/cost/spend-guard";
import { ProviderError } from "../../src/lib/llm/embedder";

const noSleep = { sleep: async () => {} };

describe("SpendGuard", () => {
  it("refuses a reservation that would pass the cap, without reserving anything", () => {
    const guard = new SpendGuard(0.5);
    guard.reserve(0.3, "first");
    expect(() => guard.reserve(0.3, "second")).toThrow(BudgetExceededError);
    expect(guard.reservedUsd).toBeCloseTo(0.3);
  });

  it("settles a reservation at the actual cost", () => {
    const guard = new SpendGuard(1);
    const r = guard.reserve(0.4, "call");
    guard.settle(r, 0.1);
    expect(guard.reservedUsd).toBe(0);
    expect(guard.spentUsd).toBeCloseTo(0.1);
  });

  it("counts open reservations, so parallel calls can't jointly pass the cap", () => {
    const guard = new SpendGuard(1);
    guard.reserve(0.4, "a");
    guard.reserve(0.4, "b");
    expect(() => guard.reserve(0.4, "c")).toThrow(BudgetExceededError);
  });

  it("rejects settling the same reservation twice", () => {
    const guard = new SpendGuard(1);
    const r = guard.reserve(0.1, "call");
    guard.settle(r, 0.1);
    expect(() => guard.settle(r, 0.1)).toThrow(/already settled/);
  });

  it("doesn't drift when adding many tiny float amounts", () => {
    const guard = new SpendGuard(0.000003);
    for (let i = 0; i < 3; i++) guard.settle(guard.reserve(0.000001, "tiny"), 0.000001);
    expect(guard.spentUsd).toBe(0.000003);
    expect(() => guard.reserve(0.000001, "one more")).toThrow(BudgetExceededError);
  });

  it("rejects negative or non-finite amounts", () => {
    const guard = new SpendGuard(1);
    expect(() => guard.reserve(-1, "x")).toThrow(/Invalid/);
    expect(() => guard.reserve(Number.NaN, "x")).toThrow(/Invalid/);
  });
});

describe("callWithBudget", () => {
  it("doesn't call the provider when the worst case doesn't fit", async () => {
    const guard = new SpendGuard(0.01);
    const attempt = vi.fn();
    await expect(
      callWithBudget(guard, { label: "big", worstCaseUsd: 0.02 }, attempt),
    ).rejects.toThrow(BudgetExceededError);
    expect(attempt).not.toHaveBeenCalled();
  });

  it("records the actual cost of a successful call", async () => {
    const guard = new SpendGuard(1);
    const value = await callWithBudget(guard, { label: "ok", worstCaseUsd: 0.5 }, async () => ({
      value: "done",
      actualUsd: 0.2,
    }));
    expect(value).toBe("done");
    expect(guard.spentUsd).toBeCloseTo(0.2);
    expect(guard.reservedUsd).toBe(0);
  });

  it("reserves every retry and counts each failed attempt at its worst case", async () => {
    const guard = new SpendGuard(1);
    const attempt = vi
      .fn()
      .mockRejectedValueOnce(new ProviderError("429", 429, true))
      .mockResolvedValueOnce({ value: "ok", actualUsd: 0.1 });
    await callWithBudget(guard, { label: "flaky", worstCaseUsd: 0.3, ...noSleep }, attempt);
    expect(attempt).toHaveBeenCalledTimes(2);
    expect(guard.spentUsd).toBeCloseTo(0.3 + 0.1);
  });

  it("stops retrying when the budget can't cover another attempt", async () => {
    const guard = new SpendGuard(0.5);
    const attempt = vi.fn().mockRejectedValue(new ProviderError("503", 503, true));
    await expect(
      callWithBudget(guard, { label: "down", worstCaseUsd: 0.3, ...noSleep }, attempt),
    ).rejects.toThrow(BudgetExceededError);
    expect(attempt).toHaveBeenCalledTimes(1);
  });

  it("gives up after maxRetries", async () => {
    const guard = new SpendGuard(10);
    const attempt = vi.fn().mockRejectedValue(new ProviderError("503", 503, true));
    await expect(
      callWithBudget(
        guard,
        { label: "down", worstCaseUsd: 0.1, maxRetries: 2, ...noSleep },
        attempt,
      ),
    ).rejects.toThrow("503");
    expect(attempt).toHaveBeenCalledTimes(3);
  });

  it("doesn't retry errors that aren't retryable", async () => {
    const guard = new SpendGuard(10);
    const attempt = vi.fn().mockRejectedValue(new ProviderError("400 bad request", 400, false));
    await expect(
      callWithBudget(guard, { label: "bad", worstCaseUsd: 0.1, ...noSleep }, attempt),
    ).rejects.toThrow("400");
    expect(attempt).toHaveBeenCalledTimes(1);
  });
});

describe("settlement validation", () => {
  it("records a cost above the reservation, then refuses every later reservation", () => {
    const guard = new SpendGuard(10);
    guard.settle(guard.reserve(0.1, "low estimate"), 0.3);
    expect(guard.spentUsd).toBeCloseTo(0.3);
    expect(guard.stoppedReason).toMatch(/low estimate cost \$0\.3, more than its \$0\.1/);
    expect(() => guard.reserve(0.01, "next")).toThrow(SpendGuardStoppedError);
  });

  it("accepts a cost equal to the reservation", () => {
    const guard = new SpendGuard(10);
    guard.settle(guard.reserve(0.1, "exact"), 0.1);
    expect(guard.stoppedReason).toBeUndefined();
  });

  it.each([Number.NaN, -0.01, Number.POSITIVE_INFINITY])(
    "rejects an invalid cost (%s), counts the worst case and stops",
    (bad) => {
      const guard = new SpendGuard(10);
      const r = guard.reserve(0.2, "garbage usage");
      expect(() => guard.settle(r, bad)).toThrow(SpendGuardStoppedError);
      expect(guard.spentUsd).toBeCloseTo(0.2);
      expect(() => guard.reserve(0.01, "next")).toThrow(SpendGuardStoppedError);
    },
  );

  it("returns the overrunning call's result but makes no further calls", async () => {
    const guard = new SpendGuard(10);
    const first = await callWithBudget(guard, { label: "a", worstCaseUsd: 0.1 }, async () => ({
      value: "paid for",
      actualUsd: 0.5,
    }));
    expect(first).toBe("paid for");
    const second = vi.fn();
    await expect(callWithBudget(guard, { label: "b", worstCaseUsd: 0.1 }, second)).rejects.toThrow(
      SpendGuardStoppedError,
    );
    expect(second).not.toHaveBeenCalled();
  });
});
