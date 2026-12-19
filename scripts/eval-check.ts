// Checks eval/dataset.jsonl. Makes no API call.
//   npm run eval:check              structure, item mix, the lock, and the local corpus
//   npm run eval:check -- --no-db   everything except the corpus checks (as CI runs it)
// The corpus checks: gold sources resolve, evidence quotes are verbatim, every question is
// paraphrased, and absent terms are screened (a warning only; review decides). Exits 1 on errors.
import { parseArgs } from "node:util";
import pg from "pg";
import { loadDotEnv, requireEnv } from "../src/lib/env";
import { corpusProblems } from "../src/lib/eval/corpus-checks";
import {
  countItems,
  countProblems,
  DATASET_TARGETS,
  ITEM_TYPES,
  lockProblems,
  structuralProblems,
  type Problem,
} from "../src/lib/eval/dataset";
import { loadDataset, printProblems } from "../src/lib/eval/files";

const { values } = parseArgs({ options: { "no-db": { type: "boolean", default: false } } });
loadDotEnv();
const { items, parseProblems, fixtures, lock } = await loadDataset();

const problems: Problem[] = [
  ...parseProblems,
  ...structuralProblems(items, fixtures),
  ...countProblems(items, DATASET_TARGETS, false),
  ...(lock ? lockProblems(items, lock) : []),
];
if (!values["no-db"]) {
  const client = new pg.Client({ connectionString: requireEnv("DATABASE_URL") });
  await client.connect();
  try {
    problems.push(...(await corpusProblems(client, items)));
  } finally {
    await client.end();
  }
}

const counts = countItems(items);
console.log(
  `${counts.total} of 120 items · reviewed ${counts.reviewed}/${counts.total} · ` +
    `Aditya-submitted ${counts.byAuthor.human} (target ≥ ${DATASET_TARGETS.minHuman}) · drafted ${counts.byAuthor.drafted}`,
);
for (const type of ITEM_TYPES) {
  console.log(
    `  ${type.padEnd(13)} ${String(counts.byType[type]).padStart(3)} of ${DATASET_TARGETS.byType[type]}` +
      `  (Aditya-submitted ${counts.humanByType[type]}, suggested ${DATASET_TARGETS.human[type]})`,
  );
}
console.log(
  lock ? `Frozen ${lock.frozenAt}; lock ${lock.datasetHash.slice(0, 12)}.` : "Not frozen yet.",
);
printProblems(problems);
const errors = problems.filter((p) => p.severity === "error").length;
console.log(`${errors} error(s), ${problems.length - errors} warning(s).`);
if (errors > 0) process.exitCode = 1;
