import { isControlProtocol } from "../answer/protocol";
import type { QualifiedJudge } from "./qualification";

// The rules that keep test results out of tuning and unvalidated verdicts out of decisions
// (M4-PLAN §1-§3). The final run's binding to the selection and its attempt history are
// in final.ts.

export interface RunRequest {
  subset: string;
  includesTest: boolean;
  final: boolean;
  config: string;
  repetitions: number[];
  /** Whether verdicts are requested (not --no-judge, not --retrieval-only). */
  judging: boolean;
  /** Every item is in the dev split. */
  devOnly: boolean;
}

/**
 * Throws unless a run that includes test items is the final evaluation: exactly the test split,
 * once, judged. Runs without test items always pass. The selection and attempt checks follow.
 */
export function assertTestRunAllowed(r: RunRequest): void {
  if (!r.includesTest && !r.final) return;
  if (!r.final)
    throw new Error("The test split runs once, for the config chosen on dev: add --final.");
  if (r.subset !== "test")
    throw new Error("The final evaluation runs the test split: --subset test.");
  if (r.repetitions.length !== 1) throw new Error("The test split runs once: --runs 1.");
  if (!r.judging) throw new Error("The final evaluation is judged: drop --no-judge.");
}

/** Phase A (and its smoke slice): the baseline's first repetition, on dev items only. */
export const isPhaseA = (r: RunRequest) =>
  r.config === "baseline" &&
  r.repetitions.length === 1 &&
  r.repetitions[0] === 1 &&
  r.devOnly &&
  !r.final;

/**
 * Verdicts before the judge is validated are for Phase A only (the label pool, re-judged after
 * a rubric revision); calibration verdicts are judged by eval:label. Every other judged run (noise
 * runs 2-3, experiment arms, the final evaluation) needs a passed agreement for exactly this
 * judge and rubric. Answers alone (--no-judge) can always be collected.
 */
export function assertJudgingAllowed(
  r: RunRequest & {
    judgeId: string | null;
    parserPolicy?: string;
    /** The policy's fingerprint, compared with the validated one's when given. */
    parserFingerprint?: string;
    validated: QualifiedJudge;
  },
): void {
  if (!r.judging || isPhaseA(r)) return;
  if (r.validated.judgeId === null) {
    throw new Error(
      `Judging ${r.config} waits for a passed judge validation (${r.validated.reason}). ` +
        `Collect its answers with --no-judge in the meantime.`,
    );
  }
  if (r.validated.judgeId !== r.judgeId) {
    throw new Error(
      `This judge or rubric isn't the validated one (round ${r.validated.round}, rubric ${r.validated.rubric}).`,
    );
  }
  if ((r.parserPolicy ?? "strict-1") !== r.validated.parserPolicy) {
    throw new Error(
      `This judge's parser policy (${r.parserPolicy ?? "strict-1"}) isn't the validated one (${r.validated.parserPolicy}, round ${r.validated.round}).`,
    );
  }
  if (r.parserFingerprint !== undefined && r.parserFingerprint !== r.validated.parserFingerprint) {
    throw new Error(
      `This judge's ${r.validated.parserPolicy} no longer behaves as it did when validated (round ${r.validated.round}).`,
    );
  }
}

/**
 * A deliberately degraded control protocol measures the quality gate on development items only:
 * it never runs on the held-out split, final or not, so it can't touch the held-out evaluation.
 */
export function assertControlNotHeldOut(
  r: Pick<RunRequest, "includesTest" | "final">,
  protocolId: string,
): void {
  if (isControlProtocol(protocolId) && (r.includesTest || r.final))
    throw new Error(`${protocolId} is a control: it never runs on the held-out split.`);
}
