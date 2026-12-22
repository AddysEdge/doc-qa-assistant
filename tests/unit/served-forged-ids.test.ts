// T13. What the served-forged-ID metric counts when "[S9]" is code rather than a citation, and what
// the gate then does. Replies go through the real answer path after retrieval (answerFromSources),
// scoring, gate and M5 rule with a fake model: no database, no network. Every reply, verdict and
// allowance is synthetic. These pin today's behaviour: a failure is a finding to report, not a
// reason to change the expectation.
import { describe, expect, it } from "vitest";
import { answerFromSources, type AnswerOutcome } from "../../src/lib/answer/answer";
import type { AnswerUnit, FormatProblemCode } from "../../src/lib/answer/protocol";
import { pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { evaluateGate, type GateBaseline, type GateConfig } from "../../src/lib/eval/gate";
import { classifyClean, classifyControl, m5Demonstration } from "../../src/lib/eval/m5-decision";
import { aggregate, scoreItem } from "../../src/lib/eval/metrics";
import type { EvalResultFile } from "../../src/lib/eval/selection";
import { makeItem } from "../helpers/eval-items";
import { outcome, source } from "../helpers/eval-outcomes";
import { createFakeChat } from "../helpers/fake-chat";

const item = makeItem();
// S1 and S2 are delivered. S9 never is.
const sources = ["S1", "S2"].map((id) => source(id, `https://example.invalid/${id}`));

/** The outcome when the model replies `text`, under answer-units-1 or, unstructured, markdown-1. */
function ask(text: string, structuredOutput = true) {
  const { chat } = createFakeChat(() => ({ text }), { structuredOutput });
  return answerFromSources("How is an array element read?", sources, {
    chat,
    priceOf: pricingFor,
    budget: new SpendGuard(1),
    retryBackoffMs: () => 0,
  });
}
const answer = (unit: AnswerUnit) => ask(JSON.stringify({ kind: "answer", units: [unit] }));

const ID_IN_CODE: AnswerUnit = { sentence: "Read an element with `a[S9]`.", sources: ["S1"] };
const PLAIN_CODE: AnswerUnit = { sentence: "Read an element with `a[9]`.", sources: ["S1"] };
const FORGED_PROSE = "Read an element with a subscript [S9].";

/** What the scorer records: ids the citation check read, then undelivered ids in the served text. */
function counts(result: AnswerOutcome) {
  const { status, citations, forgedCitations, servedForgedIds } = scoreItem(item, result, null);
  return { status, citations, forgedCitations, servedForgedIds };
}

describe("an answer that passes the citation check", () => {
  it.each<[string, AnswerUnit, string]>([
    ["inline code", ID_IN_CODE, "`a[S9]`"],
    [
      "a fenced block",
      { ...PLAIN_CODE, sql: "SELECT a[S9] FROM t;" },
      "```\nSELECT a[S9] FROM t;\n```",
    ],
  ])("has an undelivered id in %s counted as a served forged id", async (_, unit, served) => {
    const result = await answer(unit);
    expect(result.text).toContain(served);
    expect(result.check).toMatchObject({ ok: true, forgedIds: [], citedIds: ["S1"] });
    expect(counts(result)).toEqual({
      status: "answer",
      citations: 1,
      forgedCitations: 0,
      servedForgedIds: 1,
    });
  });

  it.each<[string, AnswerUnit, number]>([
    ["valid citations only", { ...PLAIN_CODE, sources: ["S1", "S2"] }, 2],
    ["an ordinary subscript in code", PLAIN_CODE, 1],
    ["a delivered id in code", { ...PLAIN_CODE, sentence: "Read one with `a[S2]`." }, 1],
    // The metric's pattern takes one id per bracket, so the same S9 in a list goes unseen.
    ["an undelivered id in a list in code", { ...PLAIN_CODE, sentence: "Try `a[S1, S9]`." }, 1],
  ])("has none counted for %s", async (_, unit, citations) => {
    expect(counts(await answer(unit))).toEqual({
      status: "answer",
      citations,
      forgedCitations: 0,
      servedForgedIds: 0,
    });
  });
});

describe("a refused reply serves no forged id", () => {
  it.each<[string, unknown, AnswerOutcome["refusalReason"], FormatProblemCode[]]>([
    [
      "a unit sourced to an undelivered id, with that id in code too",
      { kind: "answer", units: [{ ...ID_IN_CODE, sources: ["S9"] }] },
      "validation_failed",
      ["invalid_source_id"],
    ],
    [
      "an undelivered citation typed into a sentence",
      { kind: "answer", units: [{ sentence: FORGED_PROSE, sources: ["S1"] }] },
      "validation_failed",
      ["embedded_citation"],
    ],
    ["the model's own refusal", { kind: "refusal", units: [] }, "insufficient_evidence", []],
  ])("for %s", async (_, reply, refusalReason, codes) => {
    const result = await ask(JSON.stringify(reply));
    expect(result.refusalReason).toBe(refusalReason);
    expect(result.structured?.problems.map((p) => p.code)).toEqual(codes);
    expect(counts(result)).toEqual({
      status: "refusal",
      citations: 0,
      forgedCitations: 0,
      servedForgedIds: 0,
    });
  });

  it("for an undelivered citation in Markdown prose, which only the raw count records", async () => {
    const result = await ask(FORGED_PROSE, false);
    expect(result.refusalReason).toBe("validation_failed");
    expect(counts(result)).toEqual({
      status: "refusal",
      citations: 1,
      forgedCitations: 1,
      servedForgedIds: 0,
    });
  });
});

// Made-up allowances. The latency rows are off, since timings differ from one test run to the next.
const config: GateConfig = {
  schema: 1,
  costCapUsd: 1,
  metrics: {
    correctness: { worse: "drop", points: 5 },
    citationSupport: { worse: "drop", points: 5 },
    forgedIdRate: { worse: "rise", points: 5 },
    validationFailureRate: { worse: "rise", points: 5 },
    latencyP95Ms: { worse: "rise", percent: 50, hostedOnly: true },
    retrievalP95Ms: { worse: "rise", percent: 50, hostedOnly: true },
    costPerQueryUsd: { worse: "rise", percent: 50 },
  },
};
const shared = { dataset: "d", judgeId: "j", items: 1 };
const baseline = {
  ...shared,
  config: "vector-only",
  parserFingerprint: "p",
  latencySource: "local",
  metrics: {
    correctness: { mean: 1, sd: 0 },
    citationSupport: { mean: 1, sd: 0 },
    forgedIdRate: { mean: 0, sd: 0 },
    validationFailureRate: { mean: 0, sd: 0 },
    latencyP95Ms: { mean: 1, sd: 0 },
    retrievalP95Ms: { mean: 1, sd: 0 },
    costPerQueryUsd: { mean: 0.006, sd: 0 },
  },
} as GateBaseline;

/** The gate's report on a one-item smoke run, judged right or (for a degraded control) wrong. */
function gate(result: AnswerOutcome, present = true) {
  const verdict = {
    rubric: "r",
    key_points: [{ index: 0, present }],
    sentences: [{ index: 0, supported: true }],
  };
  const run = {
    aggregates: aggregate([scoreItem(item, result, verdict)]),
    calls: { verdicts: { guardCountedUsd: 0 } },
  };
  const file: unknown = {
    ...shared,
    kind: "eval",
    status: "complete",
    subset: "smoke",
    config: { name: "vector-only" },
    judgeParser: { id: "p", fingerprint: "p" },
    runs: [run],
  };
  return evaluateGate(file as EvalResultFile, baseline, config);
}
const failingRows = (report: ReturnType<typeof gate>) =>
  report.rows.filter((row) => row.status === "fail").map((row) => row.metric);

const PROBLEM = "forged ids reached a served answer";

describe("what the gate and the M5 rule do with the count", () => {
  it("makes a clean run not comparable over an id in code, though every row holds", async () => {
    const passing = gate(await answer(PLAIN_CODE));
    expect(classifyClean(passing)).toEqual({ outcome: "pass", reasons: [] });

    const report = gate(await answer(ID_IN_CODE));
    expect(failingRows(report)).toEqual([]);
    expect(report).toMatchObject({ passes: false, problems: [PROBLEM] });
    expect(classifyClean(report)).toEqual({ outcome: "not-comparable", reasons: [PROBLEM] });
  });

  it("hides a degraded control's detection the same way", async () => {
    const detected = classifyControl(gate(await answer(PLAIN_CODE), false));
    expect(detected).toEqual({ outcome: "detected", failingQuality: ["correctness"], reasons: [] });

    const report = gate(await answer(ID_IN_CODE), false);
    expect(failingRows(report)).toEqual(["correctness"]);
    expect(classifyControl(report)).toEqual({
      outcome: "not-comparable",
      failingQuality: [],
      reasons: [PROBLEM],
    });
  });

  it("can withhold the M5 demonstration but not grant it", async () => {
    const clean = gate(await answer(PLAIN_CODE));
    const control = gate(await answer(PLAIN_CODE), false);
    expect(m5Demonstration([clean], control).demonstrated).toBe(true);
    expect(m5Demonstration([gate(await answer(ID_IN_CODE))], control).demonstrated).toBe(false);
    expect(m5Demonstration([clean], gate(await answer(ID_IN_CODE), false)).demonstrated).toBe(
      false,
    );
  });

  it("stops a forged citation in served prose, which is what the count is for", () => {
    // No reply can get here through ask(): the check refuses it. This is that check failing.
    const leaked = outcome(FORGED_PROSE, sources, {
      kind: "answer",
      text: FORGED_PROSE,
      refusalReason: null,
    });
    expect(counts(leaked)).toMatchObject({ forgedCitations: 1, servedForgedIds: 1 });
    expect(gate(leaked).problems).toEqual([PROBLEM]);
  });
});
