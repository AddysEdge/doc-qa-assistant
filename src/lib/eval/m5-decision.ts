import type { GateReport, GateRow } from "./gate";

// The frozen M5 demonstration rule (docs/M5-CANDIDATE.md), fixed before any live control run.
// SPEC §8 accepts M5 when "a change measured to degrade quality fails the gate; a clean PR passes",
// and SPEC §6 says the blocked change must fail a quality threshold, "not just latency". This
// reads gate reports only: it never changes a threshold or a comparability check.

/** SPEC §6's quality thresholds for the blocked-PR demonstration. */
export const QUALITY_METRICS = ["correctness", "citationSupport", "validationFailureRate"] as const;

const isQuality = (row: GateRow) => (QUALITY_METRICS as readonly string[]).includes(row.metric);

export interface ControlClassification {
  /**
   * detected: comparable, and at least one quality threshold failed.
   * not-comparable: an identity problem, a missing item, verdict or metric. Never a detection.
   * not-detected: comparable, but only latency, cost or nothing failed.
   */
  outcome: "detected" | "not-comparable" | "not-detected";
  failingQuality: string[];
  reasons: string[];
}

/** What a deliberately degraded control run's gate report shows. */
export function classifyControl(report: GateReport): ControlClassification {
  const quality = report.rows.filter(isQuality);
  const reasons = [...report.problems];
  for (const metric of QUALITY_METRICS)
    if (!quality.some((row) => row.metric === metric)) reasons.push(`${metric}: no gate row`);
  for (const row of quality)
    if (row.current === null || row.baseline === null) reasons.push(`${row.metric}: not measured`);
  if (reasons.length) return { outcome: "not-comparable", failingQuality: [], reasons };
  const failingQuality = quality.filter((row) => row.status === "fail").map((row) => row.metric);
  if (failingQuality.length) return { outcome: "detected", failingQuality, reasons: [] };
  const otherFailures = report.rows.filter((row) => row.status === "fail").map((row) => row.metric);
  return {
    outcome: "not-detected",
    failingQuality: [],
    reasons: [
      otherFailures.length
        ? `only ${otherFailures.join(", ")} failed, which isn't a quality threshold`
        : "no threshold failed",
    ],
  };
}

export interface CleanClassification {
  outcome: "pass" | "fail" | "not-comparable";
  reasons: string[];
}

/** What a clean run's gate report shows: it must pass the existing gate as it stands. */
export function classifyClean(report: GateReport): CleanClassification {
  if (report.problems.length) return { outcome: "not-comparable", reasons: [...report.problems] };
  if (report.passes) return { outcome: "pass", reasons: [] };
  const failing = report.rows.filter((row) => row.status === "fail").map((row) => row.metric);
  return { outcome: "fail", reasons: [`failed: ${failing.join(", ")}`] };
}

/**
 * The demonstration holds only when every designated clean run passes and the control is
 * comparable and fails a quality threshold. An unsuccessful control stays on record as it is:
 * nothing here retries, replaces or tunes it.
 */
export function m5Demonstration(clean: GateReport[], control: GateReport) {
  const cleanRuns = clean.map(classifyClean);
  const controlRun = classifyControl(control);
  return {
    demonstrated:
      cleanRuns.length > 0 &&
      cleanRuns.every((r) => r.outcome === "pass") &&
      controlRun.outcome === "detected",
    clean: cleanRuns,
    control: controlRun,
  };
}
