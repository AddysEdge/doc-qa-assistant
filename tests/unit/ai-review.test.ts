import { describe, expect, it } from "vitest";
import {
  aiReviewPacket,
  compareAiReview,
  validateAiAnnotations,
  type AiAnnotation,
  type AiVerdict,
} from "../../src/lib/eval/ai-review";
import { canonicalJson, sha256 } from "../../src/lib/eval/dataset";
import type { LabelPacket } from "../../src/lib/eval/labels";

const source: LabelPacket = {
  version: 2,
  round: 3,
  createdAt: "2026-11-01T00:00:00Z",
  runId: "run",
  judgeId: "judge",
  rubric: "v2-schema",
  revises: null,
  tasks: Array.from({ length: 2 }, (_, i) => {
    const input = {
      question: `Question ${i}`,
      keyPoints: ["First claim", "Second claim"],
      answer: "Answer.",
      sentences: [{ text: "Answer.", passages: [{ id: "S1", content: "Evidence." }] }],
    };
    return {
      id: `t${i}`,
      itemId: `hidden-${i}`,
      calibration: i ? { keyPointFrom: "hidden", sentence: 0, passageFrom: "hidden" } : null,
      reused: null,
      input,
      inputHash: sha256(canonicalJson(input)),
    };
  }),
};
const at = new Date("2026-11-11T00:00:00Z");
const reviewer = { agent: "Codex", model: "not exposed" };
const packet = () => aiReviewPacket(source, "source-hash", reviewer, at);
const annotations = (): AiAnnotation[] =>
  packet().tasks.map((t) => ({
    kind: "ai",
    task: t.id,
    inputHash: t.inputHash,
    keyPoints: [
      { value: true, rationale: "Stated." },
      { value: false, rationale: "Omitted." },
    ],
    sentences: [{ value: true, rationale: "Supported by the passage." }],
    reviewedAt: at.toISOString(),
  }));
const verdicts = (): AiVerdict[] =>
  annotations().map((a) => ({
    task: a.task,
    inputHash: a.inputHash,
    verdict: {
      rubric: source.rubric,
      key_points: [
        { index: 0, present: true },
        { index: 1, present: false },
      ],
      sentences: [{ index: 0, supported: true }],
    },
  }));

describe("supplemental AI review", () => {
  it("projects only the exact grading inputs, excluding calibration and item identities", () => {
    const p = packet();
    expect(Object.keys(p.tasks[1]!)).toEqual(["id", "inputHash", "input"]);
    expect(p.tasks.map((t) => t.input)).toEqual(source.tasks.map((t) => t.input));
    p.tasks[0]!.input.answer = "Changed";
    expect(source.tasks[0]!.input.answer).toBe("Answer.");
    expect(p.humanValidation).toBe(false);
  });

  it("refuses corrupt or duplicate source inputs", () => {
    const bad = structuredClone(source);
    bad.tasks[0]!.input.answer = "Tampered";
    expect(() => aiReviewPacket(bad, "hash", reviewer, at)).toThrow(/hash/);
    bad.tasks = [source.tasks[0]!, source.tasks[0]!];
    expect(() => aiReviewPacket(bad, "hash", reviewer, at)).toThrow(/Duplicate/);
  });

  it.each(["missing", "duplicate", "unknown"])("refuses %s annotations", (kind) => {
    const a = annotations();
    if (kind === "missing") a.pop();
    else if (kind === "duplicate") a[1] = structuredClone(a[0]!);
    else a[1]!.task = "unknown";
    expect(() => validateAiAnnotations(packet(), a)).toThrow();
  });

  it("refuses a changed hash or source input", () => {
    const a = annotations();
    a[0]!.inputHash = "different";
    expect(() => validateAiAnnotations(packet(), a)).toThrow(/hash/);
    const p = packet();
    p.tasks[0]!.input.question = "Changed";
    expect(() => validateAiAnnotations(p, annotations())).toThrow(/hash/);
  });

  it("requires every decision to have a boolean and its own rationale", () => {
    const a = annotations();
    a[0]!.sentences[0]!.rationale = " ";
    expect(() => validateAiAnnotations(packet(), a)).toThrow(/rationale/);
    a[0]!.sentences[0] = { value: "yes" as unknown as boolean, rationale: "Claim." };
    expect(() => validateAiAnnotations(packet(), a)).toThrow(/boolean/);
  });

  it("refuses truncated decisions and annotations older than the review", () => {
    const a = annotations();
    a[0]!.keyPoints.pop();
    expect(() => validateAiAnnotations(packet(), a)).toThrow(/count/);
    const b = annotations();
    b[0]!.reviewedAt = source.createdAt;
    expect(() => validateAiAnnotations(packet(), b)).toThrow(/predates/);
  });

  it("computes AI agreement without making the result eligible as human evidence", () => {
    const v = verdicts();
    v[0]!.verdict.key_points[1]!.present = true;
    const r = compareAiReview(packet(), annotations(), v);
    expect(r.keyPoints).toMatchObject({
      n: 4,
      matches: 3,
      agreement: 0.75,
      reviewerNo: 2,
      judgeNo: 1,
    });
    expect(r.keyPoints.kappa).toBeCloseTo(0.5);
    expect(r.sentences.agreement).toBe(1);
    expect(r.disagreements).toEqual([{ task: "t0", kind: "keyPoint", index: 1 }]);
    expect(r.humanValidation).toBe(false);
    expect(r.qualifiesForSelection).toBe(false);
    expect(r).not.toHaveProperty("passes");
  });

  it.each(["missing", "hash", "rubric", "index", "length", "boolean"])(
    "rejects %s verdicts rather than silently repairing the comparison",
    (kind) => {
      const v = verdicts();
      if (kind === "missing") v.pop();
      else if (kind === "hash") v[0]!.inputHash = "different";
      else if (kind === "rubric") v[0]!.verdict.rubric = "v1";
      else if (kind === "index") v[0]!.verdict.sentences[0]!.index = 9;
      else if (kind === "length") v[0]!.verdict.sentences = [];
      else v[0]!.verdict.sentences[0]!.supported = "yes" as unknown as boolean;
      expect(() => compareAiReview(packet(), annotations(), v)).toThrow();
    },
  );
});
