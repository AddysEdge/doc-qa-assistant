import { describe, expect, it } from "vitest";
import { pacificDate, QuotaExhaustedError } from "../../src/lib/cost/quota";
import { callWithBudget, SpendGuard } from "../../src/lib/cost/spend-guard";

describe("pacificDate", () => {
  it.each([
    ["2026-10-19T06:59:59Z", "2026-10-18"], // 23:59:59 PDT
    ["2026-10-19T07:00:00Z", "2026-10-19"], // midnight PDT
    ["2026-11-02T07:59:59Z", "2026-11-01"], // 23:59:59 PST, after DST ended on Nov 1
    ["2026-11-02T08:00:00Z", "2026-11-02"],
  ])("puts %s on %s", (at, day) => {
    expect(pacificDate(new Date(at))).toBe(day);
  });
});

describe("an attempt refused before dispatch", () => {
  it("settles at $0 instead of its full reservation, and isn't retried", async () => {
    const guard = new SpendGuard(1);
    let attempts = 0;
    await expect(
      callWithBudget(
        guard,
        { label: "answer", worstCaseUsd: 0.07, backoffMs: () => 0 },
        async () => {
          attempts++;
          throw new QuotaExhaustedError("gemini-3.8-flash", "2026-10-19", 20, 20);
        },
      ),
    ).rejects.toBeInstanceOf(QuotaExhaustedError);
    expect(attempts).toBe(1);
    expect(guard.spentUsd).toBe(0);
    expect(guard.reservedUsd).toBe(0);
  });
});
