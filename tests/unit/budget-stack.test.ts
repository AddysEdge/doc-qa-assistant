import { describe, expect, it, vi } from "vitest";
import {
  BudgetExceededError,
  callWithBudget,
  SpendGuard,
  stackBudgets,
  type Budget,
} from "../../src/lib/cost/spend-guard";

describe("stackBudgets", () => {
  it("needs every budget to have room: a per-request cap can't replace the total", async () => {
    const perRequest = new SpendGuard(0.6);
    const total = new SpendGuard(0.25); // less left in the approved total than one request allows
    const stacked = stackBudgets([perRequest, total]);
    const attempt = vi.fn();
    await expect(
      callWithBudget(stacked, { label: "answer", worstCaseUsd: 0.3 }, attempt),
    ).rejects.toThrow(BudgetExceededError);
    expect(attempt).not.toHaveBeenCalled();
    // The per-request reservation made before the total refused it was released, not spent.
    expect(perRequest.reservedUsd).toBe(0);
    expect(perRequest.spentUsd).toBe(0);
  });

  it("settles the actual cost in every budget", async () => {
    const a = new SpendGuard(1);
    const b = new SpendGuard(1);
    await callWithBudget(stackBudgets([a, b]), { label: "x", worstCaseUsd: 0.5 }, async () => ({
      value: 1,
      actualUsd: 0.1,
    }));
    expect([a.spentUsd, b.spentUsd]).toEqual([0.1, 0.1]);
    expect([a.reservedUsd, b.reservedUsd]).toEqual([0, 0]);
  });

  it("works with asynchronous budgets, like the Postgres ledger", async () => {
    const inner = new SpendGuard(1);
    const asyncBudget: Budget = {
      reserve: async (usd, label) => inner.reserve(usd, label),
      settle: async (r, usd) => inner.settle(r, usd),
    };
    await callWithBudget(asyncBudget, { label: "x", worstCaseUsd: 0.2 }, async () => ({
      value: 1,
      actualUsd: 0.05,
    }));
    expect(inner.spentUsd).toBeCloseTo(0.05);
  });
});
