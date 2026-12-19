import { canonicalJson, sha256 } from "./dataset";
import {
  parserPolicyIdentity,
  parseVerdictUnder,
  type JudgeInput,
  type JudgeReply,
  type ParsePath,
  type ParserPolicy,
  type Rubric,
} from "./judge";
import {
  classifyReply,
  JUDGE_DIAGNOSTIC_SCHEMA,
  type CapturedReply,
  type ItemDiagnosis,
} from "./judge-diagnostic";
import type { JudgeVerdict } from "./metrics";
import type { JudgmentRecord } from "./store";

// Offline recovery of a verdict from a reply a judge-reply diagnostic captured privately: the
// capture is checked against everything recorded about it, then read under the frozen parser
// policy. Nothing is called, reserved or settled: that call was charged when it was made.

/** The parts of a judge-reply diagnostic report that recovery checks a capture against. */
export interface DiagnosticReport {
  schema: string;
  run: string;
  judge: { id: string };
  privateCaptures: string;
  items: ItemDiagnosis[];
}

// The parser's problems quote nothing from a reply except a "rubric" value: reports drop it.
const sanitized = (problem: string | null) =>
  problem && problem.replace(/rubric is .*?, expected/s, "rubric is another value, expected");

/** What both a capture and its report entry record about a reply, apart from its text. */
const recordedMeta = (r: Omit<JudgeReply, "text" | "parseProblem">) => ({
  attempt: r.attempt,
  stopReason: r.stopReason,
  servedBy: r.servedBy,
  blocks: r.blocks ?? null,
  usage: r.usage,
  countedInputTokens: r.countedInputTokens,
  countMs: r.countMs,
  generationMs: r.generationMs,
  costUsd: r.costUsd,
  reservationUsd: r.reservationUsd,
});

/**
 * Why a capture can't be recovered, or its verdict and how it was read. It must be this run's,
 * item's and judge's, of exactly the stored grading input, served by the judge's model and
 * finished normally, identical to what the diagnostic report recorded about it (metadata and
 * structure), and readable under the policy. Verdict values decide nothing here.
 */
export function checkCapture(opts: {
  capture: CapturedReply;
  report: DiagnosticReport;
  runId: string;
  itemId: string;
  judgeKey: string;
  judgeModel: string;
  storedInputHash: string;
  input: JudgeInput;
  inputHash: string;
  rubric: Rubric;
  policy: ParserPolicy;
}):
  | { ok: true; verdict: JudgeVerdict; path: ParsePath; reported: ItemDiagnosis }
  | { ok: false; problems: string[] } {
  const { capture, report } = opts;
  const problems: string[] = [];
  if (report.schema !== JUDGE_DIAGNOSTIC_SCHEMA)
    problems.push("not a judge-reply diagnostic report");
  if (report.run !== opts.runId || capture.runId !== opts.runId) problems.push("another run");
  if (capture.itemId !== opts.itemId) problems.push("another item");
  if (report.judge.id !== opts.judgeKey || capture.judgeId !== opts.judgeKey)
    problems.push("another judge");
  if (capture.inputHash !== opts.storedInputHash || opts.inputHash !== opts.storedInputHash)
    problems.push("not the stored grading input");
  if (capture.servedBy !== opts.judgeModel) problems.push(`served by ${capture.servedBy}`);
  if (capture.stopReason !== "end_turn") problems.push(`stopped: ${capture.stopReason}`);
  const reported = report.items.find((i) => i.itemId === opts.itemId);
  const entry = reported?.replies.find((r) => r.attempt === capture.attempt);
  if (!reported || !entry) problems.push("the report has no such reply");
  else {
    if (reported.inputHash !== capture.inputHash) problems.push("the report names another input");
    if (canonicalJson(recordedMeta(capture)) !== canonicalJson(recordedMeta(entry)))
      problems.push("its metadata differs from the report's");
    if (sanitized(capture.parseProblem) !== entry.parseProblem)
      problems.push("its parse problem differs from the report's");
    if (
      canonicalJson(classifyReply(capture.text, opts.input, opts.rubric)) !==
      canonicalJson(entry.structure)
    )
      problems.push("its text no longer has the structure the report recorded");
  }
  if (problems.length) return { ok: false, problems };
  const parsed = parseVerdictUnder(opts.policy, capture.text, opts.input, opts.rubric);
  if (typeof parsed === "string")
    return { ok: false, problems: [`not readable under ${opts.policy.id}: ${sanitized(parsed)}`] };
  return { ok: true, verdict: parsed.verdict, path: parsed.path, reported: reported! };
}

/**
 * The done record a recovered verdict is saved as: the capture's own usage and times (its total
 * time wasn't measured, so it's absent), the guard's count from the report, its parse and
 * recovery provenance, and the error record it replaces, kept whole.
 */
export function recoveredRecord(opts: {
  capture: CapturedReply;
  captureFile: string;
  captureSha256: string;
  reportFile: string;
  reportSha256: string;
  verdict: JudgeVerdict;
  path: ParsePath;
  policy: ParserPolicy;
  reported: ItemDiagnosis;
  supersedes: JudgmentRecord;
  at: Date;
}): JudgmentRecord {
  const { capture } = opts;
  return {
    status: "done",
    inputHash: capture.inputHash,
    verdict: opts.verdict,
    parser: {
      policy: opts.policy.id,
      fingerprint: parserPolicyIdentity(opts.policy),
      path: opts.path,
    },
    attempts: 1,
    generationAttempts: opts.reported.calls.generation,
    tokenCountAttempts: opts.reported.calls.tokenCount,
    usage: capture.usage,
    timings: { countMs: capture.countMs, generationMs: capture.generationMs },
    costUsd: capture.costUsd,
    countedUsd: opts.reported.guardCountedUsd,
    ...(opts.supersedes.provider && { provider: opts.supersedes.provider }),
    ...(opts.supersedes.providerTier && { providerTier: opts.supersedes.providerTier }),
    recovery: {
      from: "judge-reply-diagnostic",
      report: { file: opts.reportFile, sha256: opts.reportSha256 },
      capture: {
        file: opts.captureFile,
        sha256: opts.captureSha256,
        capturedAt: capture.capturedAt,
      },
      recoveredAt: opts.at.toISOString(),
    },
    supersedes: opts.supersedes,
  };
}

/** A record's identity, for provenance: the sha256 of its canonical JSON. */
export const recordSha256 = (record: unknown) => sha256(canonicalJson(record));
