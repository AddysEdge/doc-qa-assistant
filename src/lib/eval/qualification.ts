import { existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { readFile } from "node:fs/promises";
import path from "node:path";
import {
  aiReviewPacket,
  compareAiReview,
  type AiAnnotation,
  type AiReviewPacket,
} from "./ai-review";
import { canonicalJson } from "./dataset";
import { committedFile, fileSha256, uncommitted } from "./label-files";
import { AGREEMENT_THRESHOLD, MIN_NEGATIVES, type LabelPacket } from "./labels";
import { roundBinding, validatedJudge, verifyAgreement, type ValidatedJudge } from "./validation";

export const QUALIFICATION_FILE = "eval/qualification.json";
export const AI_CRITERIA = {
  agreementPerKind: AGREEMENT_THRESHOLD,
  minimumReviewerNegativesPerKind: MIN_NEGATIVES,
} as const;

export interface AiQualificationPolicy {
  schema: 1;
  mode: "ai-review";
  humanValidation: false;
  authorizedOn: string;
  scope: "AI-evaluated portfolio release; independent human validation incomplete";
  reviewId: string;
  criteria: { agreementPerKind: number; minimumReviewerNegativesPerKind: number };
  evidence: Record<
    "inputs" | "annotations" | "comparison" | "method" | "packet" | "agreement" | "datasetLock",
    string
  >;
  judge: {
    judgeId: string;
    rubric: string;
    parserPolicy: string;
    parserFingerprint: string;
  };
}

export interface AiEvaluationBasis {
  mode: "ai-review";
  humanValidation: false;
  policySha256: string;
  reviewId: string;
  comparisonSha256: string;
  inputsSha256: string;
  annotationsSha256: string;
}

export interface HumanEvaluationBasis {
  mode: "human";
  humanValidation: true;
  round: number;
  agreementSha256: string;
}
export type EvaluationBasis = AiEvaluationBasis | HumanEvaluationBasis;

/** AI success is deliberately NOT assignable to ValidatedJudge: round is null, not a human round. */
export interface AiQualifiedJudge {
  judgeId: string;
  rubric: string;
  parserPolicy: string;
  parserFingerprint: string;
  round: null;
  agreementSha256: string;
  basis: AiEvaluationBasis;
  reason: null;
}
export type QualifiedJudge = ValidatedJudge | AiQualifiedJudge;

export function evaluationBasis(judge: QualifiedJudge): EvaluationBasis | null {
  if (judge.judgeId === null) return null;
  if ("basis" in judge) return judge.basis;
  return {
    mode: "human",
    humanValidation: true,
    round: judge.round,
    agreementSha256: judge.agreementSha256,
  };
}

/** Missing metadata is legacy human-mode evidence only; it can never be adopted implicitly as AI. */
export function basisProblems(
  basis: EvaluationBasis | null | undefined,
  judge: QualifiedJudge,
): string[] {
  const expected = evaluationBasis(judge);
  if (!expected) return ["no qualified judge"];
  if (!basis && expected.mode === "human") return [];
  return canonicalJson(basis ?? null) === canonicalJson(expected)
    ? []
    : ["another or missing evaluation basis; human and AI evidence cannot be mixed"];
}

export function sameEvaluationBasis(
  a: EvaluationBasis | null | undefined,
  b: EvaluationBasis | null | undefined,
) {
  for (const basis of [a, b])
    if (
      basis &&
      ((basis.mode !== "human" && basis.mode !== "ai-review") ||
        basis.humanValidation !== (basis.mode === "human"))
    )
      return false;
  if (!a && !b) return true;
  if (!a) return b?.mode === "human" && b.humanValidation === true;
  if (!b) return a.mode === "human" && a.humanValidation === true;
  return canonicalJson(a) === canonicalJson(b);
}

const json = async <T>(file: string) => JSON.parse(await readFile(file, "utf8")) as T;
const same = (a: unknown, b: unknown) => canonicalJson(a) === canonicalJson(b);

async function aiEvidence(reviewId: string, root: string) {
  if (!/^[a-z0-9][a-z0-9-]{0,79}$/.test(reviewId)) throw new Error("Invalid AI review id");
  const dir = path.join(root, "eval/ai-reviews", reviewId);
  const files = {
    inputs: path.join(dir, "inputs.json"),
    annotations: path.join(dir, "annotations.jsonl"),
    comparison: path.join(dir, "comparison.json"),
    method: path.join(dir, "METHOD.md"),
    datasetLock: path.join(root, "eval/dataset.lock.json"),
  };
  for (const file of Object.values(files))
    if (!existsSync(file)) throw new Error(`Missing AI evidence: ${path.relative(root, file)}`);
  if (uncommitted(Object.values(files), root).length)
    throw new Error("AI evidence must be committed unchanged");
  const inputs = await json<AiReviewPacket>(files.inputs);
  const annotations = (await readFile(files.annotations, "utf8"))
    .trim()
    .split(/\r?\n/)
    .map((line) => JSON.parse(line) as AiAnnotation);
  const comparison = await json<
    ReturnType<typeof compareAiReview> & {
      schema: string;
      inputsCommit: string;
      inputsSha256: string;
      annotationsCommit: string;
      annotationsSha256: string;
      sourceAgreement: { file: string; sha256: string };
    }
  >(files.comparison);
  const packetFile = path.join(root, `eval/labels/round-${inputs.source.round}/packet.json`);
  const agreementFile = path.join(root, `eval/labels/round-${inputs.source.round}/agreement.json`);
  const packet = await json<LabelPacket>(packetFile);
  const packetSha = await fileSha256(packetFile);
  if (!packetSha || packetSha !== inputs.source.packetSha256)
    throw new Error("AI source packet changed");
  if (!same(inputs, aiReviewPacket(packet, packetSha, inputs.reviewer, new Date(inputs.createdAt))))
    throw new Error("AI inputs differ from their exact source projection");
  const checked = await verifyAgreement(inputs.source.round, root);
  if (checked.problems.length || !checked.record)
    throw new Error(`AI source agreement is invalid: ${checked.problems.join("; ")}`);
  const record = checked.record;
  const binding = await roundBinding(inputs.source.round, root);
  if (
    binding.problems.length ||
    binding.judgeId !== inputs.source.judgeId ||
    binding.rubric !== inputs.source.rubric ||
    record.runId !== inputs.source.runId
  )
    throw new Error("AI judge, rubric or run binding changed");
  const expected = compareAiReview(inputs, annotations, record.verdicts);
  for (const key of Object.keys(expected) as (keyof typeof expected)[])
    if (!same(comparison[key], expected[key])) throw new Error(`AI comparison mismatch: ${key}`);
  if (
    comparison.schema !== "ai-review-comparison-1" ||
    comparison.inputsSha256 !== (await fileSha256(files.inputs)) ||
    comparison.annotationsSha256 !== (await fileSha256(files.annotations)) ||
    comparison.sourceAgreement.sha256 !== checked.sha256 ||
    comparison.sourceAgreement.file !== `eval/labels/round-${inputs.source.round}/agreement.json` ||
    comparison.annotationsCommit !== committedFile(files.annotations, root) ||
    comparison.inputsCommit !== committedFile(files.inputs, root)
  )
    throw new Error("AI comparison provenance mismatch");
  const comparisonCommit = committedFile(files.comparison, root)!;
  for (const before of [comparison.inputsCommit, comparison.annotationsCommit]) {
    if (before === comparisonCommit)
      throw new Error("AI inputs and annotations must be committed before comparison");
    execFileSync("git", ["-C", root, "merge-base", "--is-ancestor", before, comparisonCommit], {
      stdio: "pipe",
    });
  }
  for (const [name, stats] of [
    ["key points", expected.keyPoints],
    ["sentences", expected.sentences],
  ] as const) {
    if (
      (stats.agreement ?? 0) < AI_CRITERIA.agreementPerKind ||
      stats.reviewerNo < AI_CRITERIA.minimumReviewerNegativesPerKind
    )
      throw new Error(`AI ${name} do not meet the frozen agreement/negative-example criteria`);
  }
  const evidence = Object.fromEntries(
    await Promise.all(
      Object.entries({ ...files, packet: packetFile, agreement: agreementFile }).map(
        async ([key, file]) => [key, (await fileSha256(file))!],
      ),
    ),
  ) as AiQualificationPolicy["evidence"];
  return {
    evidence,
    judge: {
      judgeId: binding.judgeId,
      rubric: binding.rubric,
      parserPolicy: binding.parserPolicy.id,
      parserFingerprint: binding.parserPolicy.fingerprint,
    },
    report: expected,
  };
}

/** Produces a policy for a reviewed commit. It grants evidence qualification, never spending. */
export async function prepareAiQualification(
  reviewId: string,
  authorizedOn: string,
  root = ".",
): Promise<AiQualificationPolicy> {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(authorizedOn) || !Number.isFinite(Date.parse(authorizedOn)))
    throw new Error("Use the authorization date YYYY-MM-DD");
  const { evidence, judge } = await aiEvidence(reviewId, root);
  return {
    schema: 1,
    mode: "ai-review",
    humanValidation: false,
    authorizedOn,
    scope: "AI-evaluated portfolio release; independent human validation incomplete",
    reviewId,
    criteria: { ...AI_CRITERIA },
    evidence,
    judge,
  };
}

/** Human mode is unchanged; AI mode is explicit, committed, hash-bound and verified on every use. */
export async function qualifiedJudge(root = "."): Promise<QualifiedJudge> {
  const file = path.join(root, QUALIFICATION_FILE);
  if (!existsSync(file)) return validatedJudge(root);
  try {
    if (uncommitted([file], root).length)
      throw new Error("Commit the evaluation qualification policy");
    const policy = await json<AiQualificationPolicy | { schema: 1; mode: "human" }>(file);
    if (policy.schema !== 1) throw new Error("Unknown evaluation qualification schema");
    if (policy.mode === "human") return validatedJudge(root);
    if (policy.mode !== "ai-review") throw new Error("Unknown evaluation qualification mode");
    const expected = await prepareAiQualification(policy.reviewId, policy.authorizedOn, root);
    if (!same(policy, expected))
      throw new Error("AI qualification policy, criteria or evidence changed");
    return {
      ...policy.judge,
      round: null,
      agreementSha256: policy.evidence.comparison,
      basis: {
        mode: "ai-review",
        humanValidation: false,
        policySha256: (await fileSha256(file))!,
        reviewId: policy.reviewId,
        comparisonSha256: policy.evidence.comparison,
        inputsSha256: policy.evidence.inputs,
        annotationsSha256: policy.evidence.annotations,
      },
      reason: null,
    };
  } catch (error) {
    return {
      judgeId: null,
      reason: `Evaluation qualification refused: ${error instanceof Error ? error.message : String(error)}`,
    };
  }
}
