// Gate prerequisites only: file/git reads, no provider, environment loader or database client.
import { readFile } from "node:fs/promises";
import path from "node:path";
import { canonicalJson, lockProblems } from "./dataset";
import { loadDataset } from "./files";
import {
  BASELINE_FILE,
  GATE_CONFIG_FILE,
  GATED_METRICS,
  buildBaseline,
  type GateBaseline,
  type GateConfig,
} from "./gate";
import { uncommitted } from "./label-files";
import { evaluationBasis, qualifiedJudge } from "./qualification";
import { executionIdentity, identityDifferences, readEvidence, verifySelection } from "./selection";

export async function gatePreflight(root = ".") {
  const { items, lock, parseProblems } = await loadDataset(path.join(root, "eval"));
  if (
    !lock ||
    parseProblems.some((p) => p.severity === "error") ||
    lockProblems(items, lock).length
  )
    throw new Error("The frozen dataset must verify before the gate can run");
  const qualified = await qualifiedJudge(root);
  const { record } = await verifySelection({ root, lock, validated: qualified });
  const baseline = JSON.parse(
    await readFile(path.join(root, BASELINE_FILE), "utf8"),
  ) as GateBaseline;
  const config = JSON.parse(
    await readFile(path.join(root, GATE_CONFIG_FILE), "utf8"),
  ) as GateConfig;
  if (config.schema !== 1 || !Number.isFinite(config.costCapUsd) || config.costCapUsd <= 0)
    throw new Error("The gate needs a finite positive per-run spending cap");
  if (
    uncommitted(
      [BASELINE_FILE, baseline.source.file, GATE_CONFIG_FILE].map((file) => path.join(root, file)),
      root,
    ).length
  )
    throw new Error("Commit the gate baseline, configuration and source evidence first");
  const evidence = await readEvidence(baseline.source.file, root);
  if (evidence.sha256 !== baseline.source.sha256)
    throw new Error("The gate baseline source evidence changed");
  if (
    !evidence.result.runs?.length ||
    evidence.result.runs.some(
      (run) =>
        identityDifferences(executionIdentity(run.identity), record.selectedIdentity).length > 0,
    )
  )
    throw new Error("The gate baseline differs from the committed selection's execution identity");
  if (baseline.latencySource !== "local" && baseline.latencySource !== "github-hosted")
    throw new Error("The baseline latency source is invalid");
  const expected = buildBaseline({
    evidence,
    lock,
    validated: qualified,
    chosen: record.chosen,
    latencySource: baseline.latencySource,
    at: new Date(baseline.createdAt),
  });
  if (canonicalJson(expected) !== canonicalJson(baseline))
    throw new Error("The gate baseline no longer follows from its qualified source evidence");
  for (const metric of GATED_METRICS) {
    if (config.metrics[metric].hostedOnly && baseline.latencySource !== "github-hosted") continue;
    const { mean, sd } = baseline.metrics[metric];
    if (mean === null || sd === null || !Number.isFinite(mean) || !Number.isFinite(sd))
      throw new Error(`The gate baseline is missing a required ${metric} measurement`);
  }
  return {
    ready: true,
    config: record.chosen,
    qualification: evaluationBasis(qualified),
    costCapUsd: config.costCapUsd,
    latencyGated: baseline.latencySource === "github-hosted",
    providerCalls: 0,
  };
}
