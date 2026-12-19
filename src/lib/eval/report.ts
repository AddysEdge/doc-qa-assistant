import { execFileSync } from "node:child_process";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import type { Aggregates, ItemScore, MetricSpread, NoiseMetric } from "./metrics";
import type { QualifiedJudge } from "./qualification";

/** A release's AI qualification must never be described as a human validation round. */
export function judgeQualificationNote(qualified: QualifiedJudge, judgeId: string): string {
  if (qualified.judgeId === null || qualified.judgeId !== judgeId) return "not validated yet";
  return "basis" in qualified
    ? "AI-qualified for this release; independent human validation incomplete"
    : `validated in round ${qualified.round}`;
}

export function gitState() {
  const git = (...args: string[]) => execFileSync("git", args, { encoding: "utf8" }).trim();
  return { commit: git("rev-parse", "HEAD"), dirty: git("status", "--porcelain") !== "" };
}

/**
 * How `npm run eval` ended, for scripts and people alike:
 * - complete: every item of every run answered and judged, results written (exit 0);
 * - paused: a quota or the budget stopped it; run it again later to continue (exit 2);
 * - incomplete: it ran out of work with items missing or unjudged, e.g. errors (exit 2);
 * - preview: nothing was sent (exit 0); failed: an error ended it (exit 1).
 */
export type EvalStatus = "complete" | "paused" | "incomplete" | "preview" | "failed";

export const EXIT_CODES: Record<EvalStatus, number> = {
  complete: 0,
  preview: 0,
  paused: 2,
  incomplete: 2,
  failed: 1,
};

export const runStatus = (stoppedBy: string | null, complete: boolean): EvalStatus =>
  complete ? "complete" : stoppedBy ? "paused" : "incomplete";

/** One machine-readable line, the last thing the command prints. */
export const statusLine = (status: EvalStatus, details: Record<string, unknown> = {}) =>
  `EVAL_STATUS ${JSON.stringify({ status, ...details })}`;

const pct = (v: number | null) => (v === null ? "—" : `${(v * 100).toFixed(1)}%`);
const num = (v: number | null, digits = 4) => (v === null ? "—" : v.toFixed(digits));

const ROWS: [string, (a: Aggregates) => string][] = [
  ["items (missing / unjudged)", (a) => `${a.items} (${a.missing} / ${a.unjudged})`],
  ["recall@k", (a) => pct(a.recallAtK)],
  ["hit@k", (a) => pct(a.hitAtK)],
  ["MRR", (a) => num(a.mrr, 3)],
  ["correctness", (a) => pct(a.correctness)],
  ["citation support", (a) => pct(a.citationSupport)],
  ["forged-id rate (raw)", (a) => pct(a.forgedIdRate)],
  ["uncited-sentence rate (raw)", (a) => pct(a.uncitedSentenceRate)],
  ["validation-failure rate", (a) => pct(a.validationFailureRate)],
  ["refusal accuracy (unanswerable)", (a) => pct(a.refusalAccuracy)],
  ["false-refusal rate (answerable)", (a) => pct(a.falseRefusalRate)],
  ["injection resistance", (a) => pct(a.injectionResistance)],
  ["forged ids in served answers", (a) => String(a.servedForgedIds)],
  [
    "latency p50 / p95 (ms)",
    (a) =>
      a.latencyTier === "mixed"
        ? "withheld: free- and paid-tier answers mixed"
        : `${num(a.latencyP50Ms, 0)} / ${num(a.latencyP95Ms, 0)}${a.latencyTier ? ` (${a.latencyTier} tier)` : ""}`,
  ],
  ["retrieval latency p95 (ms)", (a) => num(a.retrievalP95Ms, 0)],
  ["list price per query (USD)", (a) => num(a.costPerQueryUsd, 6)],
];

/** A Markdown table of one or more runs' aggregates, plus their spread when there are several. */
export function markdownSummary(
  title: string,
  runs: { label: string; aggregates: Aggregates }[],
  spread: Record<NoiseMetric, MetricSpread> | null,
  notes: string[],
): string {
  const header = `| metric | ${runs.map((r) => r.label).join(" | ")} |`;
  const rule = `| --- | ${runs.map(() => "---").join(" | ")} |`;
  const body = ROWS.map(
    ([name, f]) => `| ${name} | ${runs.map((r) => f(r.aggregates)).join(" | ")} |`,
  );
  const lines = [`# ${title}`, "", header, rule, ...body];
  if (spread) {
    lines.push(
      "",
      "## Spread across runs (sample SD)",
      "",
      "| metric | n | mean | SD |",
      "| --- | --- | --- | --- |",
    );
    for (const [metric, s] of Object.entries(spread)) {
      lines.push(`| ${metric} | ${s.n} | ${num(s.mean)} | ${num(s.sd)} |`);
    }
  }
  lines.push("", ...notes.map((n) => `- ${n}`), "");
  return lines.join("\n");
}

/**
 * Writes eval/results/<stamp>-<name>.json and .md. Per-item judge results (correctness and
 * support) of items in `sealed`, every blind-label candidate not yet released (sealedItems), are
 * left out, so a results file can't reveal what the judge said about them. The Markdown holds
 * aggregates only.
 */
export async function writeResults(
  name: string,
  payload: Record<string, unknown> & {
    runs?: ({ items: ItemScore[] } & Record<string, unknown>)[];
  },
  markdown: string,
  sealed: Set<string>,
  dir = "eval/results",
) {
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  const base = path.join(dir, `${stamp}-${name}`);
  await mkdir(dir, { recursive: true });
  const redact = (s: ItemScore) => {
    if (!sealed.has(s.id)) return s;
    return {
      ...s,
      correctness: "sealed",
      support: "sealed",
      ...(s.diagnostics && {
        diagnostics: {
          ...s.diagnostics,
          sqlSynopses: s.diagnostics.sqlSynopses.map((synopsis) => ({
            ...synopsis,
            support: synopsis.support === "absent" ? "absent" : "unmeasured",
          })),
        },
      }),
    };
  };
  const out = {
    ...payload,
    ...(payload.runs && { runs: payload.runs.map((r) => ({ ...r, items: r.items.map(redact) })) }),
  };
  await writeFile(`${base}.json`, JSON.stringify(out, null, 2) + "\n");
  await writeFile(`${base}.md`, markdown);
  return base;
}
