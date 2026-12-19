// Judge validation (SPEC §5.4): the maintainer's blind labels against the judge's verdicts. No API call.
//   npm run eval:agreement [-- --round N]     the latest round by default
// Runs only once every task of the round has a committed label for its exact input and a
// verdict from the round's judge. Writes eval/labels/round-N/agreement.json and .md, once: a
// round's report is never rewritten, so a failed round stays on record next to its revalidation.
import { parseArgs } from "node:util";
import pg from "pg";
import { readAppConfig } from "../src/lib/config";
import { loadDotEnv } from "../src/lib/env";
import { listRounds, roundPaths } from "../src/lib/eval/label-files";
import { EvalStore } from "../src/lib/eval/store";
import { agreementMarkdown, writeAgreement } from "../src/lib/eval/validation";

const { values } = parseArgs({ options: { round: { type: "string" } } });
loadDotEnv();
const round = values.round ? Number(values.round) : (await listRounds()).at(-1);
if (!round || !Number.isInteger(round)) throw new Error("No validation round yet.");

const pool = new pg.Pool({ connectionString: readAppConfig().databaseUrl, max: 2 });
try {
  const record = await writeAgreement(round, { store: new EvalStore(pool) });
  console.log(agreementMarkdown(record));
  console.log(`Wrote ${roundPaths(round).agreement} and .md. Commit them; later steps require it.`);
  if (!record.report.passes) process.exitCode = 1;
} finally {
  await pool.end();
}
