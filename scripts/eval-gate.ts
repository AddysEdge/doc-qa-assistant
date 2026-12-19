// The CI quality gate (SPEC §6). Reads files and compares numbers: no API call, key or database.
//   npm run eval:gate -- --results eval/results/<file>.json
// Compares one smoke run with eval/baseline.json under eval/gate.config.json, prints the table
// (and adds it to the GitHub job summary when there is one). Exit 0 passes, 1 fails.
//   npm run eval:gate -- baseline --results <file>.json [--latency-source github-hosted]
// Writes eval/baseline.json from a qualified 3-run smoke results file of the selected config. It's
// updated only by a reviewed commit, so an existing baseline needs --replace.
import { appendFile, readFile, writeFile } from "node:fs/promises";
import { parseArgs } from "node:util";
import { loadDataset } from "../src/lib/eval/files";
import {
  BASELINE_FILE,
  buildBaseline,
  evaluateGate,
  GATE_CONFIG_FILE,
  gateMarkdown,
  type GateBaseline,
  type GateConfig,
} from "../src/lib/eval/gate";
import {
  executionIdentity,
  identityDifferences,
  readEvidence,
  verifySelection,
} from "../src/lib/eval/selection";
import { uncommitted } from "../src/lib/eval/label-files";
import { qualifiedJudge, basisProblems } from "../src/lib/eval/qualification";
import { gatePreflight } from "../src/lib/eval/gate-preflight";
import { classifyClean, classifyControl } from "../src/lib/eval/m5-decision";

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    results: { type: "string" },
    "latency-source": { type: "string", default: "local" },
    replace: { type: "boolean", default: false },
    // M5: how the frozen demonstration rule reads this run (src/lib/eval/m5-decision.ts).
    role: { type: "string" },
  },
});
const readJson = async <T>(file: string) => JSON.parse(await readFile(file, "utf8")) as T;

try {
  if (positionals[0] === "preflight") {
    console.log(JSON.stringify(await gatePreflight()));
  } else if (!values.results) {
    throw new Error("--results <file> is required (or use preflight)");
  } else if (positionals[0] === "baseline") {
    const source = values["latency-source"];
    if (source !== "local" && source !== "github-hosted")
      throw new Error("--latency-source must be local or github-hosted");
    const { lock } = await loadDataset();
    if (!lock) throw new Error("The dataset isn't frozen yet.");
    const validated = await qualifiedJudge();
    const { record } = await verifySelection({ lock, validated });
    const evidence = await readEvidence(values.results);
    if (
      "basis" in validated &&
      evidence.result.runs?.some(
        (run) =>
          identityDifferences(executionIdentity(run.identity), record.selectedIdentity).length > 0,
      )
    )
      throw new Error(
        "The gate baseline's execution identity differs from the committed selection",
      );
    const baseline = buildBaseline({
      evidence,
      lock,
      validated,
      chosen: record.chosen,
      latencySource: source,
    });
    await writeFile(BASELINE_FILE, JSON.stringify(baseline, null, 2) + "\n", {
      flag: values.replace ? "w" : "wx",
    });
    console.log(`Wrote ${BASELINE_FILE} for ${baseline.config}. A reviewed commit updates it.`);
  } else {
    const result = await readJson<import("../src/lib/eval/selection").EvalResultFile>(
      values.results,
    );
    const baseline = await readJson<GateBaseline>(BASELINE_FILE);
    if (
      result.qualification?.mode === "ai-review" ||
      baseline.qualification?.mode === "ai-review"
    ) {
      const qualified = await qualifiedJudge();
      const problems = [
        ...basisProblems(result.qualification, qualified),
        ...basisProblems(baseline.qualification, qualified),
      ];
      if (problems.length) throw new Error(problems.join("; "));
      if (uncommitted([BASELINE_FILE, baseline.source.file]).length)
        throw new Error("Commit the AI gate baseline and source evidence first");
      if ((await readEvidence(baseline.source.file)).sha256 !== baseline.source.sha256)
        throw new Error("AI gate baseline source evidence changed");
    }
    const report = evaluateGate(result, baseline, await readJson<GateConfig>(GATE_CONFIG_FILE));
    const table = gateMarkdown(report);
    console.log(table);
    if (values.role === "control" || values.role === "clean") {
      const m5 = values.role === "control" ? classifyControl(report) : classifyClean(report);
      console.log(`M5 ${values.role} run: ${JSON.stringify(m5)}`);
    } else if (values.role !== undefined) throw new Error("--role must be control or clean");
    if (process.env.GITHUB_STEP_SUMMARY) await appendFile(process.env.GITHUB_STEP_SUMMARY, table);
    if (!report.passes) process.exitCode = 1;
  }
} catch (err) {
  console.error(err instanceof Error ? err.message : String(err));
  process.exitCode = 1;
}
