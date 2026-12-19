import { canonicalJson, sha256 } from "./dataset";
import type { JudgeInput } from "./judge";
import type { LabelPacket } from "./labels";
import type { JudgeVerdict } from "./metrics";

/** Supplemental model-to-model review. Nothing here creates a human validation record. */
export interface AiReviewPacket {
  schema: "ai-review-inputs-1";
  kind: "ai";
  humanValidation: false;
  createdAt: string;
  source: {
    round: number;
    packetSha256: string;
    runId: string;
    judgeId: string;
    rubric: string;
  };
  reviewer: { agent: string; model: string };
  exposure: {
    aggregateReportsSeen: true;
    perTaskJudgeDecisionsSeenBeforeReview: false;
    calibrationIdentitiesHidden: true;
  };
  tasks: { id: string; inputHash: string; input: JudgeInput }[];
}

export interface AiDecision {
  value: boolean;
  rationale: string;
}

/** Different fields from HumanLabel, and a separate directory, prevent accidental reuse. */
export interface AiAnnotation {
  kind: "ai";
  task: string;
  inputHash: string;
  keyPoints: AiDecision[];
  sentences: AiDecision[];
  reviewedAt: string;
}

export function aiReviewPacket(
  packet: LabelPacket,
  packetSha256: string,
  reviewer: AiReviewPacket["reviewer"],
  at = new Date(),
): AiReviewPacket {
  if (packet.tasks.some((t) => t.inputHash !== sha256(canonicalJson(t.input))))
    throw new Error("A source task has a different input hash");
  if (new Set(packet.tasks.map((t) => t.id)).size !== packet.tasks.length)
    throw new Error("Duplicate source task");
  return {
    schema: "ai-review-inputs-1",
    kind: "ai",
    humanValidation: false,
    createdAt: at.toISOString(),
    source: {
      round: packet.round,
      packetSha256,
      runId: packet.runId,
      judgeId: packet.judgeId,
      rubric: packet.rubric,
    },
    reviewer,
    exposure: {
      aggregateReportsSeen: true,
      perTaskJudgeDecisionsSeenBeforeReview: false,
      calibrationIdentitiesHidden: true,
    },
    tasks: packet.tasks.map(({ id, inputHash, input }) => ({
      id,
      inputHash,
      input: structuredClone(input),
    })),
  };
}

export function validateAiAnnotations(packet: AiReviewPacket, annotations: AiAnnotation[]) {
  if (
    packet.schema !== "ai-review-inputs-1" ||
    packet.kind !== "ai" ||
    packet.humanValidation !== false
  )
    throw new Error("Not an AI review packet");
  if (new Set(packet.tasks.map((t) => t.id)).size !== packet.tasks.length)
    throw new Error("Duplicate review task");
  if (annotations.length !== packet.tasks.length) throw new Error("Incomplete AI review");
  const byTask = new Map(annotations.map((a) => [a.task, a]));
  if (byTask.size !== annotations.length) throw new Error("Duplicate AI annotation");
  for (const task of packet.tasks) {
    const a = byTask.get(task.id);
    if (!a || a.kind !== "ai") throw new Error(`${task.id}: missing AI annotation`);
    if (a.inputHash !== task.inputHash || task.inputHash !== sha256(canonicalJson(task.input)))
      throw new Error(`${task.id}: input hash mismatch`);
    if (
      a.keyPoints?.length !== task.input.keyPoints.length ||
      a.sentences?.length !== task.input.sentences.length
    )
      throw new Error(`${task.id}: decision count mismatch`);
    if (
      [...a.keyPoints, ...a.sentences].some(
        (d) =>
          typeof d.value !== "boolean" || typeof d.rationale !== "string" || !d.rationale.trim(),
      )
    )
      throw new Error(`${task.id}: each decision needs a boolean and rationale`);
    if (
      !Number.isFinite(Date.parse(a.reviewedAt)) ||
      Date.parse(a.reviewedAt) < Date.parse(packet.createdAt)
    )
      throw new Error(`${task.id}: annotation predates review`);
  }
}

export interface AiVerdict {
  task: string;
  inputHash: string;
  verdict: JudgeVerdict;
}

function stats(pairs: [boolean, boolean][]) {
  const n = pairs.length;
  const reviewerNo = pairs.filter(([a]) => !a).length;
  const judgeNo = pairs.filter(([, b]) => !b).length;
  const matches = pairs.filter(([a, b]) => a === b).length;
  const agreement = n ? matches / n : null;
  const expected = n ? ((n - reviewerNo) * (n - judgeNo) + reviewerNo * judgeNo) / (n * n) : 1;
  return {
    n,
    matches,
    agreement,
    kappa: agreement !== null && expected !== 1 ? (agreement - expected) / (1 - expected) : null,
    reviewerNo,
    judgeNo,
  };
}

export function compareAiReview(
  packet: AiReviewPacket,
  annotations: AiAnnotation[],
  verdicts: AiVerdict[],
) {
  validateAiAnnotations(packet, annotations);
  const byTask = new Map(verdicts.map((v) => [v.task, v]));
  if (byTask.size !== verdicts.length || verdicts.length !== packet.tasks.length)
    throw new Error("Incomplete or duplicate source verdicts");
  const keyPoints: [boolean, boolean][] = [];
  const sentences: [boolean, boolean][] = [];
  const disagreements: { task: string; kind: "keyPoint" | "sentence"; index: number }[] = [];
  for (const a of annotations) {
    const v = byTask.get(a.task);
    if (!v || v.inputHash !== a.inputHash || v.verdict.rubric !== packet.source.rubric)
      throw new Error(`${a.task}: verdict binding mismatch`);
    if (
      v.verdict.key_points.length !== a.keyPoints.length ||
      v.verdict.sentences.length !== a.sentences.length
    )
      throw new Error(`${a.task}: verdict decision count mismatch`);
    for (const [kind, decisions, targets, pairs] of [
      ["keyPoint", a.keyPoints, v.verdict.key_points.map((d) => [d.index, d.present]), keyPoints],
      ["sentence", a.sentences, v.verdict.sentences.map((d) => [d.index, d.supported]), sentences],
    ] as const) {
      decisions.forEach((d, index) => {
        const target = targets[index];
        if (!target || target[0] !== index || typeof target[1] !== "boolean")
          throw new Error(`${a.task}: invalid verdict index or boolean`);
        pairs.push([d.value, target[1]]);
        if (d.value !== target[1]) disagreements.push({ task: a.task, kind, index });
      });
    }
  }
  return {
    kind: "ai-to-ai-comparison" as const,
    humanValidation: false as const,
    qualifiesForSelection: false as const,
    tasks: annotations.length,
    keyPoints: stats(keyPoints),
    sentences: stats(sentences),
    pooled: stats([...keyPoints, ...sentences]),
    disagreements,
  };
}
