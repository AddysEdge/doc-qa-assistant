import type { DatasetLock } from "./dataset";
import { noise, type Aggregates } from "./metrics";
import {
  executionIdentity,
  identityDifferences,
  resultProblems,
  type ExecutionIdentity,
  type EvalResultFile,
  type Evidence,
} from "./selection";
import {
  basisProblems,
  evaluationBasis,
  sameEvaluationBasis,
  type EvaluationBasis,
  type QualifiedJudge,
} from "./qualification";

// The CI quality gate (SPEC §6): one smoke run against the committed baseline. It only compares
// numbers already in files, so it makes no call of any kind. A run that can't be compared fails:
// the gate never passes with items, verdicts or metrics missing.

export const BASELINE_FILE = "eval/baseline.json";
export const GATE_CONFIG_FILE = "eval/gate.config.json";

/** What makes one metric fail: how far it may get worse, whichever allowance is larger. */
export interface GateRule {
  worse: "drop" | "rise";
  /** Allowance in percentage points, for a rate. */
  points?: number;
  /** Allowance as a percentage of the baseline's mean, for a time or a cost. */
  percent?: number;
  /** Allowance in baseline standard deviations. */
  noiseMultiple?: number;
  /** Only comparable against a baseline measured on GitHub-hosted runners. */
  hostedOnly?: boolean;
}

export const GATED_METRICS = [
  "correctness",
  "citationSupport",
  "forgedIdRate",
  "validationFailureRate",
  "latencyP95Ms",
  "retrievalP95Ms",
  "costPerQueryUsd",
] as const;
export type GatedMetric = (typeof GATED_METRICS)[number];

export interface GateConfig {
  schema: 1;
  /** The most one run may count, answers and verdicts together. */
  costCapUsd: number;
  metrics: Record<GatedMetric, GateRule>;
}

/** eval/baseline.json: the chosen config's smoke means and spreads. */
export interface GateBaseline {
  schema: 1;
  createdAt: string;
  config: string;
  dataset: string;
  judgeId: string;
  rubric: string;
  parserFingerprint: string;
  qualification?: EvaluationBasis;
  /** Required for AI-reviewed baselines: exact model, prompt, protocol, corpus and retrieval. */
  executionIdentity?: ExecutionIdentity;
  items: number;
  runs: number;
  /** Where its latencies were measured. Only GitHub-hosted ones can be gated on. */
  latencySource: "github-hosted" | "local";
  source: { file: string; sha256: string };
  metrics: Record<GatedMetric, { mean: number | null; sd: number | null }>;
}

export interface GateRow {
  metric: GatedMetric;
  baseline: number | null;
  current: number | null;
  /** How much worse this run is; negative when it's better. */
  worseBy: number | null;
  allowed: number | null;
  status: "pass" | "fail" | "not gated";
  note?: string;
}

export interface GateReport {
  config: string;
  rows: GateRow[];
  /** Why this run can't pass, whatever its metrics say. */
  problems: string[];
  countedUsd: number;
  passes: boolean;
  qualification?: EvaluationBasis;
  /** Candidate pipeline changes are measured by the gate, not automatically forbidden. */
  executionChanges?: string[];
}

const allowance = (rule: GateRule, mean: number, sd: number | null) =>
  Math.max(
    rule.points !== undefined ? rule.points / 100 : 0,
    rule.percent !== undefined ? (Math.abs(mean) * rule.percent) / 100 : 0,
    rule.noiseMultiple !== undefined && sd !== null ? rule.noiseMultiple * sd : 0,
  );

/** One metric of one run against the baseline. A metric that can't be compared fails. */
function compare(
  metric: GatedMetric,
  rule: GateRule,
  current: number | null,
  baseline: GateBaseline,
): GateRow {
  const { mean, sd } = baseline.metrics[metric];
  const row = { metric, baseline: mean, current, worseBy: null, allowed: null };
  if (rule.hostedOnly && baseline.latencySource !== "github-hosted")
    return {
      ...row,
      status: "not gated",
      note: "the baseline's latencies aren't from GitHub-hosted runners",
    };
  if (current === null || mean === null)
    return { ...row, status: "fail", note: "not measured, so it can't pass" };
  const worseBy = rule.worse === "drop" ? mean - current : current - mean;
  const allowed = allowance(rule, mean, sd);
  return { ...row, worseBy, allowed, status: worseBy > allowed ? "fail" : "pass" };
}

/**
 * The gate's verdict on a results file of exactly one smoke run. Anything that makes the
 * comparison meaningless is a problem, and any problem fails it: another dataset, judge, policy
 * or config than the baseline's, or a run with items missing or unjudged.
 */
export function evaluateGate(
  result: EvalResultFile,
  baseline: GateBaseline,
  config: GateConfig,
): GateReport {
  const problems: string[] = [];
  let executionChanges: string[] = [];
  if (!sameEvaluationBasis(result.qualification, baseline.qualification))
    problems.push("another or missing evaluation basis than the baseline's");
  if (baseline.qualification?.mode === "ai-review") {
    const identity = result.runs?.[0]?.identity;
    if (!baseline.executionIdentity || !identity)
      problems.push("AI gate execution identity is missing");
    else
      executionChanges = identityDifferences(
        executionIdentity(identity),
        baseline.executionIdentity,
      );
  }
  if (result.kind !== "eval" || result.status !== "complete")
    problems.push("not a complete eval run");
  if (result.subset !== "smoke") problems.push(`subset ${String(result.subset)}, not smoke`);
  if (!Array.isArray(result.runs) || result.runs.length !== 1)
    problems.push("the gate reads exactly one run");
  if (result.dataset !== baseline.dataset) problems.push("another dataset than the baseline's");
  if (result.judgeId !== baseline.judgeId) problems.push("another judge than the baseline's");
  if (result.judgeParser?.fingerprint !== baseline.parserFingerprint)
    problems.push("verdicts read under another policy than the baseline's");
  if (result.config?.name !== baseline.config)
    problems.push(`config ${String(result.config?.name)}, not the baseline's ${baseline.config}`);
  const run = result.runs?.[0];
  const aggregates = (run?.aggregates ?? {}) as Partial<Aggregates>;
  if (!run) problems.push("no run in the file");
  if (aggregates.items !== baseline.items)
    problems.push(`${String(aggregates.items)} items, not the baseline's ${baseline.items}`);
  if ((aggregates.missing ?? 1) > 0) problems.push("items are missing");
  if ((aggregates.unjudged ?? 1) > 0) problems.push("items are unjudged");
  if ((aggregates.servedForgedIds ?? 1) > 0) problems.push("forged ids reached a served answer");
  const verdicts = (run as { calls?: { verdicts?: { guardCountedUsd?: number } } } | undefined)
    ?.calls?.verdicts?.guardCountedUsd;
  if (run && verdicts === undefined) problems.push("the run's verdict costs are missing");
  const countedUsd = (aggregates.countedUsd ?? 0) + (verdicts ?? 0);
  if (countedUsd > config.costCapUsd)
    problems.push(`the run counted $${countedUsd.toFixed(6)}, over its $${config.costCapUsd} cap`);
  const rows = GATED_METRICS.map((metric) =>
    compare(metric, config.metrics[metric], aggregates[metric] ?? null, baseline),
  );
  return {
    config: baseline.config,
    rows,
    problems,
    countedUsd,
    ...(baseline.qualification && { qualification: baseline.qualification }),
    ...(baseline.qualification?.mode === "ai-review" && { executionChanges }),
    passes: !problems.length && rows.every((r) => r.status !== "fail"),
  };
}

const NAMES: Record<GatedMetric, string> = {
  correctness: "correctness",
  citationSupport: "citation support",
  forgedIdRate: "forged-id rate (raw)",
  validationFailureRate: "validation-failure rate",
  latencyP95Ms: "p95 end-to-end latency (ms)",
  retrievalP95Ms: "p95 retrieval latency (ms)",
  costPerQueryUsd: "list price per query (USD)",
};
const value = (metric: GatedMetric, v: number | null) => {
  if (v === null) return "—";
  if (metric.endsWith("Ms")) return v.toFixed(0);
  if (metric === "costPerQueryUsd") return v.toFixed(6);
  return `${(v * 100).toFixed(1)}%`;
};

/** The table for the job summary, and the reason for any failure. */
export function gateMarkdown(report: GateReport): string {
  return [
    `# Quality gate: ${report.passes ? "PASS" : "FAIL"} (${report.config} on smoke)`,
    "",
    "| metric | baseline | this run | worse by | allowed | result |",
    "| --- | --- | --- | --- | --- | --- |",
    ...report.rows.map(
      (r) =>
        `| ${NAMES[r.metric]} | ${value(r.metric, r.baseline)} | ${value(r.metric, r.current)} | ${value(r.metric, r.worseBy)} | ${value(r.metric, r.allowed)} | ${r.status}${r.note ? `: ${r.note}` : ""} |`,
    ),
    "",
    `This run counted $${report.countedUsd.toFixed(6)} at list price.`,
    ...(report.executionChanges?.length
      ? [`Candidate pipeline identity changes: ${report.executionChanges.join(", ")}.`]
      : []),
    ...(report.qualification?.mode === "ai-review"
      ? [
          "Evaluation basis: AI-reviewed portfolio release; independent human validation incomplete.",
        ]
      : []),
    ...report.problems.map((p) => `- **${p}**`),
    "",
  ].join("\n");
}

/**
 * The baseline from a qualified smoke results file: complete, judged by the validated judge, on
 * the current lock, with at least 3 runs of the chosen config. It's the same evidence selection
 * accepts, and a baseline is updated only by a reviewed commit of this file.
 */
export function buildBaseline(opts: {
  evidence: Evidence;
  lock: DatasetLock;
  validated: QualifiedJudge;
  chosen: string;
  latencySource: GateBaseline["latencySource"];
  at?: Date;
}): GateBaseline {
  const { evidence, validated, chosen } = opts;
  const result = evidence.result as EvalResultFile;
  const problems = resultProblems(evidence, chosen, opts.lock);
  if (validated.judgeId === null) throw new Error(`No validated judge: ${validated.reason}`);
  problems.push(...basisProblems(result.qualification, validated));
  if (result.judgeId !== validated.judgeId) problems.push("judged by another judge");
  if (result.judgeParser?.fingerprint !== validated.parserFingerprint)
    problems.push("read under another policy");
  if ((result.runs?.length ?? 0) < 3) problems.push("a baseline needs at least 3 runs");
  if (problems.length) throw new Error(`Not a baseline: ${problems.join("; ")}`);
  const spread = noise(result.runs.map((r) => r.aggregates));
  return {
    schema: 1,
    createdAt: (opts.at ?? new Date()).toISOString(),
    config: chosen,
    dataset: result.dataset,
    judgeId: validated.judgeId,
    rubric: validated.rubric,
    parserFingerprint: validated.parserFingerprint,
    ...("basis" in validated && { qualification: evaluationBasis(validated)! }),
    ...("basis" in validated && { executionIdentity: executionIdentity(result.runs[0]!.identity) }),
    items: result.runs[0]!.aggregates.items,
    runs: result.runs.length,
    latencySource: opts.latencySource,
    source: { file: evidence.file, sha256: evidence.sha256 },
    metrics: Object.fromEntries(
      GATED_METRICS.map((m) => [m, { mean: spread[m].mean, sd: spread[m].sd }]),
    ) as GateBaseline["metrics"],
  };
}
