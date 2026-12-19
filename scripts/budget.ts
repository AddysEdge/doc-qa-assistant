// The Postgres spending ledger.
//   npm run budget -- status [--name demo]
//   npm run budget -- create --name demo --cap-usd 3.00   (records an approval the maintainer gave)
//   npm run budget -- retire --name eval-run --reason "…" --yes   (a decision the maintainer made)
//   npm run budget -- reserve-ci --name ci-stage --stage clean-pr --sha <head> --yes
//   npm run budget -- settle-ci --name ci-stage --receipt <receipt.json> --yes
// reserve-ci holds each repetition's full per-run cap for a paid GitHub gate run before it's
// authorized; settle-ci settles those reservations from the run's receipt (src/lib/cost/ci-mirror.ts).
// There is no command to raise an existing cap: a bigger cap is a new approval. Retiring stops a
// row for good, keeping its cap, spending and events; it's refused while anything is in flight.
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import pg from "pg";
import { reserveMirror, settleMirror } from "../src/lib/cost/ci-mirror";
import { LedgerBudget } from "../src/lib/cost/ledger";
import { isPaidStage, type GateReceipt } from "../src/lib/eval/gate-run";
import { loadDotEnv, requireEnv } from "../src/lib/env";

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    name: { type: "string" },
    "cap-usd": { type: "string" },
    reason: { type: "string" },
    stage: { type: "string" },
    sha: { type: "string" },
    receipt: { type: "string" },
    yes: { type: "boolean", default: false },
  },
});
loadDotEnv();
const command = positionals[0] ?? "status";
const name = values.name ?? process.env.ANSWER_BUDGET_NAME;
if (!name || !["status", "create", "retire", "reserve-ci", "settle-ci"].includes(command)) {
  throw new Error(
    "Usage: npm run budget -- status|create|retire|reserve-ci|settle-ci --name <name> [--cap-usd <usd>] [--reason <why>] [--stage <s> --sha <head>] [--receipt <file>] [--yes]",
  );
}

const pool = new pg.Pool({ connectionString: requireEnv("DATABASE_URL") });
try {
  if (command === "create") {
    const cap = Number(values["cap-usd"]);
    await LedgerBudget.create(pool, name, cap);
    console.log(`Created budget "${name}" with a $${cap} cap.`);
  }
  if (command === "retire") {
    if (!values.reason) throw new Error("retire needs --reason");
    if (!values.yes) {
      console.log(`Preview only: add --yes to retire "${name}". Nothing changed.`);
    } else {
      await LedgerBudget.retire(pool, name, values.reason);
      console.log(`Retired budget "${name}": it can't reserve again. Cap and spending are kept.`);
    }
  }
  if (command === "reserve-ci") {
    const stage = values.stage ?? "";
    if (!isPaidStage(stage)) throw new Error("reserve-ci needs --stage <authorized stage>");
    const cap = (
      JSON.parse(readFileSync("eval/gate.config.json", "utf8")) as { costCapUsd: number }
    ).costCapUsd;
    if (!values.yes) {
      console.log(`Preview only: add --yes to reserve $${cap} per repetition of ${stage}.`);
    } else {
      await reserveMirror(pool, name, stage, values.sha ?? "", cap);
      console.log(`Reserved ${stage} at ${values.sha} in "${name}".`);
    }
  }
  if (command === "settle-ci") {
    if (!values.receipt) throw new Error("settle-ci needs --receipt <file>");
    const receipt = JSON.parse(readFileSync(values.receipt, "utf8")) as GateReceipt;
    if (!values.yes) {
      console.log(`Preview only: add --yes to settle ${receipt.stage} from its receipt.`);
    } else {
      const { settled } = await settleMirror(pool, name, receipt);
      console.log(JSON.stringify(settled, null, 2));
    }
  }
  const status = await LedgerBudget.status(pool, name);
  console.log(
    status ? JSON.stringify(status, null, 2) : `No budget named "${name}": nothing is approved.`,
  );
} finally {
  await pool.end();
}
