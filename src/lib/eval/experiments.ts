import type { RetrievalMode } from "../retrieval/search";
import type { Aggregates, MetricSpread, NoiseMetric } from "./metrics";
import { noise } from "./metrics";

// M4-PLAN §3: the baseline is the accepted M3 config; three experiments vary one thing each.

export interface ExperimentConfig {
  name: string;
  corpus: string;
  k: number;
  mode: RetrievalMode;
  candidates: number;
  rrfK: number;
  /** Measured with retrieval metrics only: never sent to the answer model. */
  retrievalOnly?: boolean;
}

const BASELINE: ExperimentConfig = {
  name: "baseline",
  corpus: "main",
  k: 8,
  mode: "hybrid",
  candidates: 40,
  rrfK: 60,
};

export const CONFIGS: Record<string, ExperimentConfig> = {
  baseline: BASELINE,
  "k-4": { ...BASELINE, name: "k-4", k: 4 },
  "k-12": { ...BASELINE, name: "k-12", k: 12 },
  "vector-only": { ...BASELINE, name: "vector-only", mode: "vector" },
  "fts-only": { ...BASELINE, name: "fts-only", mode: "fts", retrievalOnly: true },
  // Chunks of at most 400 tokens, ingested as corpus main-400 (free Voyage tokens).
  "chunk-400": { ...BASELINE, name: "chunk-400", corpus: "main-400" },
};

export const EXPERIMENTS = [
  { id: "E1", name: "top-k", arms: ["k-4", "k-12"] },
  { id: "E2", name: "retrieval mode", arms: ["vector-only", "fts-only"] },
  { id: "E3", name: "chunk size", arms: ["chunk-400"] },
] as const;

export function configFor(name: string): ExperimentConfig {
  const config = CONFIGS[name];
  if (!config)
    throw new Error(`No experiment config "${name}"; known: ${Object.keys(CONFIGS).join(", ")}`);
  return config;
}

/** The gate's thresholds (SPEC §6), reused to decide whether an arm really beat the baseline. */
const minChange = (floor: number, spread: MetricSpread) => Math.max(floor, 2 * (spread.sd ?? 0));

export interface ArmResult {
  config: string;
  /** Smoke-subset answer-metric runs of this arm (usually one). */
  runs: Aggregates[];
}

export interface Selection {
  chosen: string;
  reason: string;
  rows: {
    config: string;
    correctnessDelta: number | null;
    threshold: number;
    wins: boolean;
    regressions: string[];
  }[];
}

/**
 * The selection rule, fixed before any experiment runs (M4-PLAN §3). It reads dev (smoke)
 * results only; test results never reach it.
 * - An arm wins if its correctness beats the baseline's 3-run mean by more than
 *   max(3 points, 2 × the baseline's SD), and it doesn't regress citation support, the raw
 *   forged-id rate or the validation-failure rate beyond the gate's thresholds.
 * - The winner with the biggest gain is chosen. With no winner, the baseline stays.
 */
export function selectConfig(baselineRuns: Aggregates[], arms: ArmResult[]): Selection {
  const base = noise(baselineRuns);
  const value = (runs: Aggregates[], metric: NoiseMetric) => noise(runs)[metric].mean;
  const rows = arms.map((arm) => {
    const delta = (metric: NoiseMetric) => {
      const a = value(arm.runs, metric);
      const b = base[metric].mean;
      return a === null || b === null ? null : a - b;
    };
    const regressions: string[] = [];
    const support = delta("citationSupport");
    if (support !== null && -support > minChange(0.03, base.citationSupport)) {
      regressions.push("citation support");
    }
    const forged = delta("forgedIdRate");
    if (forged !== null && forged > minChange(0.01, base.forgedIdRate))
      regressions.push("forged-id rate");
    const failures = delta("validationFailureRate");
    if (failures !== null && failures > minChange(0.01, base.validationFailureRate)) {
      regressions.push("validation failures");
    }
    const correctnessDelta = delta("correctness");
    const threshold = minChange(0.03, base.correctness);
    return {
      config: arm.config,
      correctnessDelta,
      threshold,
      wins: correctnessDelta !== null && correctnessDelta > threshold && regressions.length === 0,
      regressions,
    };
  });
  const winners = rows
    .filter((r) => r.wins)
    .sort((a, b) => b.correctnessDelta! - a.correctnessDelta!);
  const best = winners[0];
  return best
    ? {
        chosen: best.config,
        reason: `correctness +${(best.correctnessDelta! * 100).toFixed(1)} points (threshold ${(best.threshold * 100).toFixed(1)}), no regressions`,
        rows,
      }
    : { chosen: "baseline", reason: "no arm beat the baseline beyond its noise threshold", rows };
}
