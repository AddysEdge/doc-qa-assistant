// Paid gate runs on GitHub (src/lib/eval/gate-run.ts): which exact run may spend, the credit check
// before each repetition, the receipt, and how a receipt settles the project ledger's mirror.
import { describe, expect, it } from "vitest";
import {
  creditProblem,
  mirrorLabel,
  mirrorSettlements,
  PAID_STAGES,
  paidRunDecision,
  receiptEntries,
  repetitionBudget,
  type GateReceipt,
  type RunContext,
} from "../../src/lib/eval/gate-run";

const SHA = "a".repeat(40);
const OTHER = "b".repeat(40);
const pr = (over: Partial<RunContext> = {}): RunContext => ({
  enabled: "true",
  authorization: `control-pr:${SHA}`,
  eventName: "pull_request",
  runAttempt: "1",
  sameRepository: true,
  headSha: SHA,
  ...over,
});

describe("which exact run may make paid calls", () => {
  it("authorizes the named stage at the named revision, on its first attempt", () => {
    expect(paidRunDecision(pr())).toEqual({
      paid: true,
      stage: "control-pr",
      repetitions: [2],
      role: "control",
    });
    expect(paidRunDecision(pr({ authorization: `clean-pr:${SHA}` }))).toMatchObject({
      paid: true,
      repetitions: [8],
      role: "clean",
    });
    expect(
      paidRunDecision(
        pr({
          eventName: "workflow_dispatch",
          mode: "hosted-baseline",
          authorization: `hosted-baseline:${SHA}`,
        }),
      ),
    ).toMatchObject({ paid: true, repetitions: [5, 6, 7], role: "clean" });
  });

  it("refuses everything else, calling nothing", () => {
    const refused: Partial<RunContext>[] = [
      { enabled: undefined },
      { enabled: "TRUE" },
      { sameRepository: false },
      { runAttempt: "2" },
      { authorization: undefined },
      { authorization: "" },
      { authorization: `control-pr:${SHA.slice(0, 12)}` },
      { authorization: `control-pr:${OTHER}` },
      { headSha: OTHER },
      { authorization: `final:${SHA}` },
      { authorization: `hosted-baseline:${SHA}` },
      { eventName: "workflow_dispatch", mode: "control-pr" },
      { eventName: "push" },
    ];
    for (const over of refused) expect(paidRunDecision(pr(over)).paid).toBe(false);
    expect(
      paidRunDecision(
        pr({
          eventName: "workflow_dispatch",
          mode: "dry-run",
          authorization: `hosted-baseline:${SHA}`,
        }),
      ).paid,
    ).toBe(false);
  });

  it("uses repetition numbers no committed run of that pipeline has used", () => {
    // answer-units-1 vector-only used 1-4 locally; the control has no run yet.
    expect(PAID_STAGES["hosted-baseline"].repetitions).toEqual([5, 6, 7]);
    expect(PAID_STAGES["clean-pr"].repetitions).toEqual([8]);
    expect(PAID_STAGES["control-pr"].repetitions).toEqual([2]);
  });
});

describe("the credit check before each repetition", () => {
  it("needs 1.5 times the next repetition's expected cost, after what this run counted", () => {
    expect(creditProblem(0.465, 0)).toBeNull();
    expect(creditProblem(0.46, 0)).not.toBeNull();
    expect(creditProblem(1.4, 0.93)).toBeNull();
    expect(creditProblem(1.4, 0.95)).toMatch(/below 1\.5 × \$0\.31/);
  });

  it("refuses without a valid figure rather than guessing one", () => {
    for (const v of [Number.NaN, 0, -1]) expect(creditProblem(v, 0)).toMatch(/no valid/);
  });
});

describe("the receipt", () => {
  it("counts spent plus anything still reserved, and calls by kind", () => {
    const [entry] = receiptEntries(
      [
        {
          name: "ci-clean-pr-r8",
          capMicros: 500_000,
          spentMicros: 280_000,
          reservedMicros: 20_000,
          stoppedReason: null,
        },
      ],
      [
        { budget: "ci-clean-pr-r8", kind: "answer", events: 30, open: 0 },
        { budget: "ci-clean-pr-r8", kind: "judge", events: 22, open: 1 },
        { budget: "ci-clean-pr-r8", kind: "count", events: 52, open: 0 },
        { budget: "ci-clean-pr-r8", kind: "embed", events: 30, open: 0 },
      ],
    );
    expect(entry).toEqual({
      budget: "ci-clean-pr-r8",
      capUsd: 0.5,
      spentUsd: 0.28,
      openReservedUsd: 0.02,
      countedUsd: 0.3,
      generationCalls: 52,
      tokenCounts: 52,
      embeddings: 30,
      openEvents: 1,
      stoppedReason: null,
    });
  });
});

const entry = (budget: string, countedUsd: number) => ({
  budget,
  capUsd: 0.5,
  spentUsd: countedUsd,
  openReservedUsd: 0,
  countedUsd,
  generationCalls: 50,
  tokenCounts: 50,
  embeddings: 30,
  openEvents: 0,
  stoppedReason: null,
});
const receipt = (over: Partial<GateReceipt> = {}): GateReceipt => ({
  schema: 1,
  kind: "gate-receipt",
  stage: "hosted-baseline",
  headSha: SHA,
  runId: "1",
  runAttempt: "1",
  protocol: "answer-units-1",
  entries: [
    entry(repetitionBudget("hosted-baseline", 5), 0.29),
    entry(repetitionBudget("hosted-baseline", 6), 0.3),
    entry("ci-hosted-baseline-assemble", 0),
  ],
  totals: { countedUsd: 0.59, generationCalls: 100, tokenCounts: 100 },
  ...over,
});
const open = [5, 6, 7].map((r, i) => ({
  id: 10 + i,
  label: mirrorLabel("hosted-baseline", r, SHA),
  micros: 500_000,
}));

describe("settling the project ledger's mirror from a receipt", () => {
  it("settles each repetition at its count, and one that never started at zero", () => {
    expect(mirrorSettlements(receipt(), open)).toEqual([
      { id: 10, label: `ci hosted-baseline r5 ${SHA}`, usd: 0.29 },
      { id: 11, label: `ci hosted-baseline r6 ${SHA}`, usd: 0.3 },
      { id: 12, label: `ci hosted-baseline r7 ${SHA}`, usd: 0 },
    ]);
  });

  it("refuses a receipt that doesn't match, so nothing is settled", () => {
    expect(() => mirrorSettlements(receipt({ runAttempt: "2" }), open)).toThrow(/re-run/);
    expect(() => mirrorSettlements(receipt({ headSha: OTHER }), open)).toThrow(/no open/);
    expect(() =>
      mirrorSettlements(
        receipt({ totals: { countedUsd: 0.5, generationCalls: 0, tokenCounts: 0 } }),
        open,
      ),
    ).toThrow(/total/);
    expect(() =>
      mirrorSettlements(
        receipt({ entries: [...receipt().entries, entry("ci-clean-pr-r8", 0.1)] }),
        open,
      ),
    ).toThrow(/unexpected/);
    expect(() =>
      mirrorSettlements(
        receipt({ entries: [entry("ci-hosted-baseline-assemble", 0.000001)] }),
        open,
      ),
    ).toThrow(/assembly/);
    expect(() => mirrorSettlements(receipt(), open.slice(1))).toThrow(/no open reservation/);
  });
});
