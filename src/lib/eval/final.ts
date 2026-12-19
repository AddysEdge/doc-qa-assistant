import type { Pool } from "pg";
import { canonicalJson, type DatasetLock } from "./dataset";
import { identityHash, type RunIdentity } from "./identity";
import {
  EvidenceError,
  executionIdentity,
  identityDifferences,
  verifySelection,
  type ExecutionIdentity,
} from "./selection";
import type { EvaluationBasis, QualifiedJudge } from "./qualification";

// The final test evaluation (M4-PLAN §3, Phase F) runs once, for the selected config.
// Attempts are recorded in Postgres against the holdout (the test split's hash), not a run id, so
// changing anything about the run can't buy another attempt. An interrupted attempt resumes with
// the same answers; a justified rerun is a new attempt, with a reason and fresh answers.

export interface FinalExecution {
  identity: ExecutionIdentity;
  judgeId: string;
  qualification?: EvaluationBasis;
}

export interface FinalAttempt {
  holdout: string;
  attempt: number;
  runId: string;
  execution: FinalExecution;
  selectionSha256: string;
  reason: string | null;
  status: "running" | "complete";
}

/** The run identity of attempt `attempt` on the holdout: its own answers, its own run id. */
export const finalRunIdentity = (
  execution: ExecutionIdentity,
  holdout: string,
  attempt: number,
): RunIdentity => ({ ...execution, repetition: 1, final: { holdout, attempt } });

export type AttemptDecision =
  | { action: "start" | "resume" | "rerun"; attempt: number; runId: string }
  | { action: "refuse"; reason: string };

/** What a start would do, given the latest attempt (pure; see beginFinalAttempt). */
export function decideAttempt(
  latest: FinalAttempt | null,
  request: {
    holdout: string;
    execution: FinalExecution;
    selectionSha256: string;
    rerunReason?: string;
  },
): AttemptDecision {
  const runId = (attempt: number) =>
    identityHash(finalRunIdentity(request.execution.identity, request.holdout, attempt));
  if (!latest) return { action: "start", attempt: 1, runId: runId(1) };
  const same =
    canonicalJson(latest.execution) === canonicalJson(request.execution) &&
    latest.selectionSha256 === request.selectionSha256;
  if (latest.status === "running" && same)
    return { action: "resume", attempt: latest.attempt, runId: latest.runId };
  if (!request.rerunReason?.trim()) {
    return {
      action: "refuse",
      reason:
        latest.status === "complete"
          ? `The test split already ran (attempt ${latest.attempt}, complete). It runs once; pass --rerun-reason to justify a fresh attempt.`
          : `Attempt ${latest.attempt} is unfinished with another identity or selection; it can only be resumed as it was, or replaced by a justified attempt (--rerun-reason).`,
    };
  }
  return { action: "rerun", attempt: latest.attempt + 1, runId: runId(latest.attempt + 1) };
}

const fromRow = (r: {
  holdout: string;
  attempt: number;
  run_id: string;
  execution: FinalExecution;
  selection_sha256: string;
  reason: string | null;
  status: "running" | "complete";
}): FinalAttempt => ({
  holdout: r.holdout,
  attempt: r.attempt,
  runId: r.run_id,
  execution: r.execution,
  selectionSha256: r.selection_sha256,
  reason: r.reason,
  status: r.status,
});

export async function finalAttempts(pool: Pool, holdout: string): Promise<FinalAttempt[]> {
  const { rows } = await pool.query(
    `SELECT * FROM eval_final_attempts WHERE holdout = $1 ORDER BY attempt`,
    [holdout],
  );
  return rows.map(fromRow);
}

/**
 * Starts, resumes or (with a reason) adds an attempt, under a lock per holdout so simultaneous
 * starts agree on one attempt. With `dryRun`, decides without recording anything.
 */
export async function beginFinalAttempt(
  pool: Pool,
  request: {
    holdout: string;
    execution: FinalExecution;
    selectionSha256: string;
    rerunReason?: string;
    dryRun?: boolean;
  },
): Promise<AttemptDecision & { action: "start" | "resume" | "rerun" }> {
  const client = await pool.connect();
  try {
    await client.query("BEGIN");
    await client.query("SELECT pg_advisory_xact_lock(hashtext($1))", [`final:${request.holdout}`]);
    const { rows } = await client.query(
      `SELECT * FROM eval_final_attempts WHERE holdout = $1 ORDER BY attempt DESC LIMIT 1`,
      [request.holdout],
    );
    const decision = decideAttempt(rows[0] ? fromRow(rows[0]) : null, request);
    if (decision.action === "refuse") throw new Error(decision.reason);
    if (decision.action !== "resume" && !request.dryRun) {
      await client.query(
        `INSERT INTO eval_final_attempts (holdout, attempt, run_id, execution, selection_sha256, reason)
         VALUES ($1, $2, $3, $4, $5, $6)`,
        [
          request.holdout,
          decision.attempt,
          decision.runId,
          request.execution,
          request.selectionSha256,
          decision.action === "rerun" ? request.rerunReason!.trim() : null,
        ],
      );
    }
    await client.query("COMMIT");
    return decision;
  } catch (err) {
    await client.query("ROLLBACK");
    throw err;
  } finally {
    client.release();
  }
}

/** Marks an attempt complete once its results file is written. */
export async function completeFinalAttempt(
  pool: Pool,
  holdout: string,
  attempt: number,
  results: string,
) {
  await pool.query(
    `UPDATE eval_final_attempts SET status = 'complete', results = $3, completed_at = now()
      WHERE holdout = $1 AND attempt = $2 AND status = 'running'`,
    [holdout, attempt, results],
  );
}

/**
 * Authorizes the final evaluation: eval/selection.json verifies, this is its chosen config,
 * judged by the validated judge, and the run's execution identity is exactly the selected one.
 * A rerun reason never relaxes any of that. Then the attempt is started or resumed.
 */
export async function authorizeFinal(opts: {
  pool: Pool;
  root?: string;
  lock: DatasetLock;
  validated: QualifiedJudge;
  /** The run as it would execute now (repetition and final attempt are filled in here). */
  identity: RunIdentity;
  judgeId: string | null;
  rerunReason?: string;
  dryRun?: boolean;
}): Promise<{
  attempt: number;
  runId: string;
  action: "start" | "resume" | "rerun";
  final: NonNullable<RunIdentity["final"]>;
}> {
  const { record, sha256 } = await verifySelection(opts);
  const execution = executionIdentity(opts.identity);
  const problems: string[] = [];
  if (execution.config.name !== record.chosen)
    problems.push(`eval/selection.json chose "${record.chosen}", not "${execution.config.name}"`);
  if (opts.judgeId !== record.judge.judgeId)
    problems.push("the final run must be judged by the validated judge and rubric");
  const differences = identityDifferences(execution, record.selectedIdentity);
  if (differences.length)
    problems.push(`its identity differs from the selected one in: ${differences.join(", ")}`);
  if (problems.length) throw new EvidenceError(problems);
  const holdout = opts.lock.testHash;
  const decision = await beginFinalAttempt(opts.pool, {
    holdout,
    execution: {
      identity: execution,
      judgeId: opts.judgeId!,
      ...(record.qualification && { qualification: record.qualification }),
    },
    selectionSha256: sha256,
    rerunReason: opts.rerunReason,
    dryRun: opts.dryRun,
  });
  return { ...decision, final: { holdout, attempt: decision.attempt } };
}
