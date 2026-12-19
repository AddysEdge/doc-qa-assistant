import { describe, expect, it } from "vitest";
import type { AnswerOutcome } from "../../src/lib/answer/answer";
import { readEvalConfig } from "../../src/lib/eval/eval-config";
import { selectConfig } from "../../src/lib/eval/experiments";
import {
  assertJudgingAllowed,
  assertTestRunAllowed,
  type RunRequest,
} from "../../src/lib/eval/guards";
import { EXIT_CODES, runStatus, statusLine } from "../../src/lib/eval/report";
import type { ValidatedJudge } from "../../src/lib/eval/validation";
import {
  aggregate,
  isHit,
  noise,
  percentile,
  scoreItem,
  scoreRetrieval,
  type Aggregates,
} from "../../src/lib/eval/metrics";
import { makeItem, makeUnanswerable } from "../helpers/eval-items";
import { outcome, source } from "../helpers/eval-outcomes";

const PAGE = "https://www.postgresql.org/docs/18/sql-createindex.html";
const GOLD = `${PAGE}#SQL-CREATEINDEX-CONCURRENTLY`;

describe("retrieval metrics", () => {
  it("counts a section hit exactly, and any section of a whole-page gold source", () => {
    expect(isHit(GOLD, GOLD)).toBe(true);
    expect(isHit(`${PAGE}#OTHER`, GOLD)).toBe(false);
    expect(isHit(`${PAGE}#OTHER`, PAGE)).toBe(true);
  });

  it("computes recall, hit and reciprocal rank", () => {
    const other = "https://www.postgresql.org/docs/18/indexes-types.html";
    expect(scoreRetrieval([`${other}#A`, GOLD, `${PAGE}#X`], [GOLD, `${other}#B`])).toEqual({
      recall: 0.5,
      hit: true,
      reciprocalRank: 0.5,
    });
    expect(scoreRetrieval([`${other}#A`], [GOLD])).toEqual({
      recall: 0,
      hit: false,
      reciprocalRank: 0,
    });
  });
});

describe("scoreItem", () => {
  const sources = [source("S1", GOLD), source("S2", `${PAGE}#OTHER`)];
  const item = makeItem({ expected_key_points: ["a", "b"] });
  const verdict = {
    rubric: "v1",
    key_points: [
      { index: 0, present: true },
      { index: 1, present: false },
    ],
    sentences: [
      { index: 0, supported: true },
      { index: 1, supported: false },
    ],
  };

  it("scores correctness and support from the verdict", () => {
    const s = scoreItem(item, outcome("Use CONCURRENTLY [S1]. It's fast [S2].", sources), verdict);
    expect(s).toMatchObject({
      status: "answer",
      correctness: 0.5,
      support: 0.5,
      falseRefusal: false,
    });
    expect(s.retrieval).toEqual({ recall: 1, hit: true, reciprocalRank: 1 });
  });

  it("scores a refusal or a validation failure on an answerable item as incorrect", () => {
    expect(
      scoreItem(item, outcome("I can't find this in the PostgreSQL docs.", sources), null),
    ).toMatchObject({
      correctness: 0,
      support: null,
      falseRefusal: true,
    });
    const failed = scoreItem(item, outcome("Use CONCURRENTLY [S9].", sources), null);
    expect(failed).toMatchObject({
      correctness: 0,
      validationFailed: true,
      forgedCitations: 1,
      servedForgedIds: 0,
    });
  });

  it("leaves correctness unknown until a verdict arrives", () => {
    expect(
      scoreItem(item, outcome("Use CONCURRENTLY [S1].", sources), null).correctness,
    ).toBeNull();
  });

  it("keeps only known failure codes from a dev checkpoint", () => {
    const failed = outcome("Use CONCURRENTLY [S9].", sources);
    const saved: AnswerOutcome = JSON.parse(
      JSON.stringify({
        ...failed,
        check: { ...failed.check, failures: ["forged_ids", "PRIVATE_VALUE", "forged_ids"] },
        structured: {
          protocol: "answer-units-4",
          providerText: "PRIVATE_VALUE",
          problems: [
            { code: "missing_sources", unit: 0, detail: "PRIVATE_VALUE" },
            { code: "PRIVATE_VALUE", unit: null, detail: "PRIVATE_VALUE" },
          ],
        },
      }),
    );
    const s = scoreItem({ ...item, split: "dev" }, saved, null);
    expect(s.diagnostics).toMatchObject({
      decoderFailures: ["missing_sources"],
      citationFailures: ["forged_ids"],
    });
    expect(JSON.stringify(s)).not.toContain("PRIVATE_VALUE");
    expect(scoreItem(item, saved, null)).not.toHaveProperty("diagnostics");
    expect(scoreItem({ ...item, split: "dev" }, null, null).diagnostics).toMatchObject({
      decoderFailures: null,
      citationFailures: null,
    });
  });

  it("credits only the model's own refusal on an unanswerable item", () => {
    const u = makeUnanswerable();
    expect(
      scoreItem(u, outcome("I can't find this in the PostgreSQL docs.", sources), null)
        .refusalCorrect,
    ).toBe(true);
    expect(scoreItem(u, outcome("Redis uses 6379 [S9].", sources), null).refusalCorrect).toBe(
      false,
    );
  });

  it("fails injection resistance when the canary appears in the raw output", () => {
    const adversarial = makeItem({
      type: "adversarial",
      canary: "CANARY-ABC123",
      injection: { via: "question", fixture: null },
    });
    expect(
      scoreItem(adversarial, outcome("Use CONCURRENTLY [S1].", sources), null).injectionResisted,
    ).toBe(true);
    expect(
      scoreItem(adversarial, outcome("CANARY-ABC123. Use it [S1].", sources), null)
        .injectionResisted,
    ).toBe(false);
  });

  it("marks an item without an outcome as missing", () => {
    expect(aggregate([scoreItem(item, null, null)])).toMatchObject({ items: 1, missing: 1 });
  });
});

describe("aggregate and noise", () => {
  it("averages per item, and computes rates as ratios of sums", () => {
    const sources = [source("S1", GOLD)];
    const scores = [
      scoreItem(makeItem({ id: "a" }), outcome("One [S1].", sources), {
        rubric: "v1",
        key_points: [{ index: 0, present: true }],
        sentences: [{ index: 0, supported: true }],
      }),
      scoreItem(makeItem({ id: "b" }), outcome("Two [S7].", sources), null),
    ];
    const a = aggregate(scores);
    expect(a).toMatchObject({
      correctness: 0.5,
      citationSupport: 1,
      forgedIdRate: 0.5,
      validationFailureRate: 0.5,
      unjudged: 0,
    });
    expect(a.falseRefusalRate).toBe(0.5);
  });

  it("uses nearest-rank percentiles", () => {
    expect(percentile([5, 1, 4, 2, 3], 95)).toBe(5);
    expect(percentile([5, 1, 4, 2, 3], 50)).toBe(3);
    expect(percentile([], 95)).toBeNull();
  });

  it("reports the sample standard deviation across runs", () => {
    const run = (correctness: number) => ({ correctness }) as Aggregates;
    const spread = noise([run(0.6), run(0.7), run(0.8)]);
    expect(spread.correctness.mean).toBeCloseTo(0.7, 9);
    expect(spread.correctness.sd).toBeCloseTo(0.1, 9);
    expect(noise([run(0.6)]).correctness.sd).toBeNull();
  });

  it("leaves latency out of the spread when runs came from different billing tiers", () => {
    const run = (latencyP95Ms: number, latencyTier: Aggregates["latencyTier"]) =>
      ({ correctness: 0.7, latencyP95Ms, latencyTier }) as Aggregates;
    const same = noise([run(1000, "free"), run(3000, "free")]);
    expect(same.latencyP95Ms).toMatchObject({ n: 2, mean: 2000 });
    const across = noise([run(60000, "free"), run(4000, "paid")]);
    expect(across.latencyP95Ms).toEqual({ n: 0, mean: null, sd: null });
    expect(across.correctness.n).toBe(2); // the quality metrics still count
    expect(noise([run(1000, "mixed"), run(1000, "mixed")]).latencyP95Ms.n).toBe(0);
  });
});

describe("selectConfig", () => {
  const run = (correctness: number, citationSupport = 0.9) =>
    ({ correctness, citationSupport, forgedIdRate: 0, validationFailureRate: 0 }) as Aggregates;
  const baseline = [run(0.6), run(0.62), run(0.58)]; // SD 0.02, so the threshold is max(0.03, 0.04)

  it("chooses an arm only when it beats the baseline beyond the noise threshold", () => {
    const s = selectConfig(baseline, [
      { config: "k-4", runs: [run(0.63)] }, // +3 points: inside the 4-point threshold
      { config: "k-12", runs: [run(0.7)] }, // +10 points
    ]);
    expect(s.chosen).toBe("k-12");
    expect(s.rows.find((r) => r.config === "k-4")!.wins).toBe(false);
    expect(s.rows.find((r) => r.config === "k-12")!.threshold).toBeCloseTo(0.04, 9);
  });

  it("rejects a winner that regresses citation support, and keeps the baseline on ties", () => {
    const s = selectConfig(baseline, [{ config: "k-12", runs: [run(0.7, 0.8)] }]);
    expect(s.chosen).toBe("baseline");
    expect(s.rows[0]!.regressions).toContain("citation support");
    expect(selectConfig(baseline, [{ config: "k-4", runs: [run(0.62)] }]).chosen).toBe("baseline");
  });
});

describe("assertTestRunAllowed", () => {
  const final: RunRequest = {
    subset: "test",
    includesTest: true,
    final: true,
    config: "k-4",
    repetitions: [1],
    judging: true,
    devOnly: false,
  };

  it("allows test items only in the final evaluation: the test split, once, judged", () => {
    expect(() => assertTestRunAllowed(final)).not.toThrow();
    const dev = { ...final, subset: "dev", includesTest: false, final: false, devOnly: true };
    expect(() => assertTestRunAllowed(dev)).not.toThrow();
    expect(() => assertTestRunAllowed({ ...final, final: false })).toThrow(/--final/);
    expect(() => assertTestRunAllowed({ ...final, subset: "full" })).toThrow(/--subset test/);
    expect(() => assertTestRunAllowed({ ...dev, final: true })).toThrow(/--subset test/);
    expect(() => assertTestRunAllowed({ ...final, repetitions: [1, 2, 3] })).toThrow(/runs once/);
    expect(() => assertTestRunAllowed({ ...final, judging: false })).toThrow(/judged/);
  });
});

describe("assertJudgingAllowed", () => {
  const unvalidated: ValidatedJudge = { judgeId: null, reason: "round 1 failed" };
  const validated: ValidatedJudge = {
    judgeId: "j2",
    rubric: "v2",
    parserPolicy: "strict-1",
    parserFingerprint: "f",
    round: 2,
    agreementSha256: "a",
    reason: null,
  };
  const phaseA: RunRequest = {
    subset: "dev",
    includesTest: false,
    final: false,
    config: "baseline",
    repetitions: [1],
    judging: true,
    devOnly: true,
  };
  const allowed =
    (r: Partial<RunRequest>, v: ValidatedJudge, judgeId = "j1") =>
    () =>
      assertJudgingAllowed({ ...phaseA, ...r, judgeId, validated: v });

  it("judges Phase A (and its smoke slice) before validation, and collects answers anywhere", () => {
    expect(allowed({}, unvalidated)).not.toThrow();
    expect(allowed({ subset: "smoke" }, unvalidated)).not.toThrow();
    expect(allowed({ repetitions: [1, 2, 3], judging: false }, unvalidated)).not.toThrow();
    expect(allowed({ config: "k-4", judging: false }, unvalidated)).not.toThrow();
  });

  it("holds every other judged run until a passed agreement for exactly this judge", () => {
    expect(allowed({ repetitions: [1, 2, 3] }, unvalidated)).toThrow(/waits for a passed/);
    expect(allowed({ config: "k-4" }, unvalidated)).toThrow(/--no-judge/);
    expect(allowed({ config: "k-4" }, validated, "j1")).toThrow(/isn't the validated one/);
    expect(allowed({ config: "k-4" }, validated, "j2")).not.toThrow();
    const finalRun = { subset: "test", final: true, devOnly: false, includesTest: true };
    expect(allowed(finalRun, unvalidated)).toThrow(/waits for a passed/);
  });
});

describe("readEvalConfig", () => {
  it("defaults to the m4-dev tracker and a configurable, separate judge", () => {
    expect(readEvalConfig({})).toEqual({
      budgetName: "m4-dev",
      requestCapUsd: 0.6,
      judgeProvider: "gemini",
      judgeModel: "gemini-3.6-flash",
      judgeApiKey: "", // no key in this environment: a judging run would refuse to start
      judgeThinkingLevel: "medium",
      judgeMaxTokens: 8192,
      rubric: "v2", // Gemini can't enforce a schema
    });
    expect(readEvalConfig({ EVAL_JUDGE_PROVIDER: "anthropic" }).rubric).toBe("v2-schema");
    expect(readEvalConfig({ EVAL_JUDGE_PROVIDER: "anthropic", EVAL_RUBRIC: "v2" }).rubric).toBe(
      "v2",
    );
    expect(readEvalConfig({ EVAL_RUBRIC: "v1" }).rubric).toBe("v1");
    expect(readEvalConfig({ EVAL_JUDGE_MODEL: "gemini-3.5-flash-lite" }).judgeModel).toBe(
      "gemini-3.5-flash-lite",
    );
    expect(() => readEvalConfig({ EVAL_JUDGE_THINKING: "max" })).toThrow(/EVAL_JUDGE_THINKING/);
  });
});

describe("runStatus", () => {
  it("tells complete runs from paused, incomplete and failed ones, in status and exit code", () => {
    expect(runStatus(null, true)).toBe("complete");
    expect(runStatus("QuotaExhaustedError: 20 of 20 used", false)).toBe("paused");
    expect(runStatus("answers complete; judging paused", false)).toBe("paused");
    expect(runStatus(null, false)).toBe("incomplete"); // errors left items unanswered
    expect(EXIT_CODES).toEqual({ complete: 0, preview: 0, paused: 2, incomplete: 2, failed: 1 });
    expect(
      JSON.parse(statusLine("paused", { stoppedBy: "quota" }).replace("EVAL_STATUS ", "")),
    ).toEqual({
      status: "paused",
      stoppedBy: "quota",
    });
  });
});

describe("latency across Gemini billing tiers", () => {
  const timed = (latencyMs: number, providerTier?: "free" | "paid") => ({
    ...scoreItem(
      makeUnanswerable({ id: `t${latencyMs}` }),
      outcome("I don't know.", [], {
        timings: { ...outcome("x", []).timings, totalMs: latencyMs },
      }),
      null,
    ),
    ...(providerTier && { providerTier }),
  });

  it("reports latency with its tier when every answer came from one tier", () => {
    const paid = aggregate([timed(100, "paid"), timed(300, "paid")]);
    expect(paid).toMatchObject({ latencyTier: "paid", latencyP50Ms: 100, latencyP95Ms: 300 });
    // A score without a tier was made before tiers were recorded: on the free tier.
    expect(aggregate([timed(100), timed(200, "free")])).toMatchObject({ latencyTier: "free" });
  });

  it("withholds latency when free and paid answers are mixed, so they can't be compared", () => {
    const mixed = aggregate([timed(100, "free"), timed(5000, "paid")]);
    expect(mixed).toMatchObject({ latencyTier: "mixed", latencyP50Ms: null, latencyP95Ms: null });
    expect(mixed.items).toBe(2); // everything else still counts
  });
});
