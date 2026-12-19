// Freezes the dataset: assigns dev/test splits and the smoke subset, and writes
// eval/dataset.lock.json. Makes no API call.
//   npm run eval:freeze                                        once all 120 items are reviewed
//   npm run eval:freeze -- --refreeze-dev --reason "…"         after a reviewed fix to dev items
// The split is seeded from the reviewed items' content, so it can't be chosen. Test items can
// never change after the freeze.
import { parseArgs } from "node:util";
import pg from "pg";
import { loadDotEnv, requireEnv } from "../src/lib/env";
import { corpusProblems } from "../src/lib/eval/corpus-checks";
import {
  countProblems,
  DATASET_TARGETS,
  freezeDataset,
  refreezeDev,
  structuralProblems,
} from "../src/lib/eval/dataset";
import { loadDataset, printProblems, saveDataset, saveLock } from "../src/lib/eval/files";

const { values } = parseArgs({
  options: { "refreeze-dev": { type: "boolean", default: false }, reason: { type: "string" } },
});
loadDotEnv();
const { items, parseProblems, fixtures, lock } = await loadDataset();
const client = new pg.Client({ connectionString: requireEnv("DATABASE_URL") });
await client.connect();
let problems;
try {
  problems = [
    ...parseProblems,
    ...structuralProblems(items, fixtures),
    ...countProblems(items, DATASET_TARGETS, true),
    ...(await corpusProblems(client, items)),
  ].filter((p) => p.severity === "error");
} finally {
  await client.end();
}
if (problems.length) {
  printProblems(problems);
  throw new Error(`${problems.length} error(s): fix them before freezing.`);
}

const now = new Date();
if (lock && !values["refreeze-dev"]) {
  throw new Error(
    'Already frozen. Use --refreeze-dev --reason "…" after a reviewed fix to dev items.',
  );
}
if (lock) {
  await saveLock(refreezeDev(items, lock, values.reason ?? "", now));
  console.log("Re-locked dev items; the test split is unchanged.");
} else {
  const frozen = freezeDataset(items, DATASET_TARGETS, now);
  await saveDataset(frozen.items);
  await saveLock(frozen.lock);
  const test = frozen.items.filter((i) => i.split === "test").length;
  console.log(
    `Frozen: ${frozen.items.length - test} dev, ${test} test, ${frozen.lock.smoke.length} smoke.`,
  );
}
