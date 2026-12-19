// Chooses the final config with the pre-registered rule (M4-PLAN §3). No API call.
//   npm run eval:select
// Reads the newest smoke results of the baseline and of each answer arm in eval/results. Each must
// be complete, judged by the validated judge and rubric, committed, on exactly the smoke subset
// and the current dataset lock, and comparable with the baseline (only its experiment's variation
// differs); the baseline needs 3 distinct runs. Any test results present stop it, so they can't
// inform the choice. Writes eval/selection.json with every source's sha256 and the selected
// execution identity; commit it before the final evaluation.
import { writeFile } from "node:fs/promises";
import { loadDataset } from "../src/lib/eval/files";
import { SELECTION_FILE, selectFromEvidence } from "../src/lib/eval/selection";
import { qualifiedJudge } from "../src/lib/eval/qualification";

const { lock } = await loadDataset();
if (!lock) throw new Error("The dataset isn't frozen yet.");
const selection = await selectFromEvidence({ lock, validated: await qualifiedJudge() });
await writeFile(SELECTION_FILE, JSON.stringify(selection, null, 2) + "\n");
for (const r of selection.rows) {
  console.log(
    `${r.config}: Δ correctness ${r.correctnessDelta === null ? "—" : (r.correctnessDelta * 100).toFixed(1)} pts vs threshold ${(r.threshold * 100).toFixed(1)}${r.regressions.length ? `; regressions: ${r.regressions.join(", ")}` : ""}`,
  );
}
console.log(
  `Chosen: ${selection.chosen} (${selection.reason}). Wrote ${SELECTION_FILE}; commit it before the final evaluation.`,
);
