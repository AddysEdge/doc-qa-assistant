// The M5 gate's paid-run plumbing in the GitHub workflow (src/lib/eval/gate-run.ts).
//   npm run gate:run -- authorize                          key=value lines for $GITHUB_OUTPUT
//   npm run gate:run -- credit --stage <s> --available <usd>   exits 1 below 1.5× the next run
//   npm run gate:run -- receipt --stage <s> --out <file>    what this run's CI ledger counted
// authorize reads QUALITY_GATE_ENABLED, GATE_PAID_RUN, GITHUB_EVENT_NAME, GITHUB_RUN_ATTEMPT,
// SAME_REPOSITORY, HEAD_SHA and GATE_MODE from the environment. credit and receipt read the CI
// database (DATABASE_URL) only; nothing here calls a provider.
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import pg from "pg";
import {
  creditProblem,
  isPaidStage,
  paidRunDecision,
  receiptEntries,
  type BudgetRow,
  type EventGroup,
  type GateReceipt,
} from "../src/lib/eval/gate-run";
import { requireEnv } from "../src/lib/env";

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    stage: { type: "string" },
    available: { type: "string" },
    out: { type: "string" },
  },
});

async function ledger(stage: string) {
  const pool = new pg.Pool({ connectionString: requireEnv("DATABASE_URL") });
  try {
    const pattern = `ci-${stage}-%`;
    const budgets = await pool.query<{
      name: string;
      cap: string;
      spent: string;
      reserved: string;
      stopped: string | null;
    }>(
      `SELECT name, cap_micros AS cap, spent_micros AS spent, reserved_micros AS reserved,
              stopped_reason AS stopped
         FROM spend_budgets WHERE name LIKE $1 ORDER BY name`,
      [pattern],
    );
    const groups = await pool.query<{ budget: string; kind: string; events: string; open: string }>(
      `SELECT budget, split_part(label, ' ', 1) AS kind, count(*) AS events,
              count(*) FILTER (WHERE status = 'reserved') AS open
         FROM spend_events WHERE budget LIKE $1 GROUP BY 1, 2`,
      [pattern],
    );
    return receiptEntries(
      budgets.rows.map((r): BudgetRow => ({
        name: r.name,
        capMicros: Number(r.cap),
        spentMicros: Number(r.spent),
        reservedMicros: Number(r.reserved),
        stoppedReason: r.stopped,
      })),
      groups.rows.map((g): EventGroup => ({
        budget: g.budget,
        kind: g.kind,
        events: Number(g.events),
        open: Number(g.open),
      })),
    );
  } finally {
    await pool.end();
  }
}

const stageArg = () => {
  const stage = values.stage ?? "";
  if (!isPaidStage(stage)) throw new Error("--stage must be an authorized stage");
  return stage;
};

try {
  const command = positionals[0];
  if (command === "authorize") {
    const env = process.env;
    const decision = paidRunDecision({
      enabled: env.QUALITY_GATE_ENABLED,
      authorization: env.GATE_PAID_RUN,
      eventName: env.GITHUB_EVENT_NAME ?? "",
      runAttempt: env.GITHUB_RUN_ATTEMPT ?? "",
      sameRepository: env.SAME_REPOSITORY === "true",
      headSha: env.HEAD_SHA ?? "",
      mode: env.GATE_MODE || undefined,
    });
    if (decision.paid) {
      console.log(`paid=true`);
      console.log(`stage=${decision.stage}`);
      console.log(`repetitions=${decision.repetitions.join(" ")}`);
      console.log(`role=${decision.role}`);
    } else {
      console.log(`paid=false`);
      console.log(`reason=${decision.reason}`);
    }
  } else if (command === "credit") {
    const stage = stageArg();
    const counted = (await ledger(stage)).reduce((n, e) => n + e.countedUsd, 0);
    const problem = creditProblem(Number(values.available), counted);
    if (problem) throw new Error(`Credit check: ${problem}. Nothing more is called.`);
    console.log(`Credit check passed: $${counted.toFixed(6)} counted so far in this run.`);
  } else if (command === "receipt") {
    const stage = stageArg();
    if (!values.out) throw new Error("receipt needs --out <file>");
    const entries = await ledger(stage);
    const protocol = await readFile(
      path.join(path.dirname(values.out), "protocol.txt"),
      "utf8",
    ).then(
      (s) => s.trim() || null,
      () => null,
    );
    const sum = (f: (e: (typeof entries)[number]) => number) =>
      entries.reduce((n, e) => n + f(e), 0);
    const receipt: GateReceipt = {
      schema: 1,
      kind: "gate-receipt",
      stage,
      headSha: process.env.HEAD_SHA ?? "",
      runId: process.env.GITHUB_RUN_ID ?? "",
      runAttempt: process.env.GITHUB_RUN_ATTEMPT ?? "",
      protocol,
      entries,
      totals: {
        countedUsd: Number(sum((e) => e.countedUsd).toFixed(6)),
        generationCalls: sum((e) => e.generationCalls),
        tokenCounts: sum((e) => e.tokenCounts),
      },
    };
    await writeFile(values.out, JSON.stringify(receipt, null, 2) + "\n");
    console.log(JSON.stringify(receipt.totals));
  } else {
    throw new Error("Usage: npm run gate:run -- authorize | credit | receipt");
  }
} catch (err) {
  console.error(err instanceof Error ? err.message : String(err));
  process.exitCode = 1;
}
