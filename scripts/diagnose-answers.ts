// The answer diagnostic (M4-PLAN): every frozen dev question of one type, answered again
// from the source run's stored passages (same text, order and ids) with one change: another
// answer model, or the answer protocol production now uses (never both). Settings, accounting
// and the citation check are production's. It makes no retrieval, embedding or judge call, saves
// nothing to the eval tables, and writes its report to results/diagnostics/, which isn't eval
// evidence (eval:select rejects its schema).
//   npm run eval:diagnose -- --source-run <id> --model claude-sonnet-5-5 --max-generation-calls 20
//   (--model the source's own model: the protocol is the change)
//   ... --yes   runs it; without --yes it only previews (no call)
// --max-generation-calls N caps the generation attempts at N, retries included, and the token
// counts at N too. The first 402 or 429 ends it. The last line is `DIAGNOSTIC_STATUS {...}`; exit 0
// when every question was attempted (or a preview), 2 when a stop left some unattempted, 1 on an
// error.
import { execFileSync } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import pg from "pg";
import { paidBudgetProblem, readAppConfig } from "../src/lib/config";
import { stopStatusesFor } from "../src/lib/cost/dispatch-gate";
import { LedgerBudget } from "../src/lib/cost/ledger";
import { pricingFor } from "../src/lib/cost/pricing";
import { SpendGuard, stackBudgets } from "../src/lib/cost/spend-guard";
import { loadDotEnv } from "../src/lib/env";
import { lockProblems, sha256, type ItemType } from "../src/lib/eval/dataset";
import { answerProtocolFor } from "../src/lib/answer/protocol";
import {
  DIAGNOSTIC_SCHEMA,
  diagnosticChanges,
  diagnosticCohort,
  outcomeSummary,
  pairedClass,
  passagesHash,
  recheck,
  runAnswerDiagnostic,
} from "../src/lib/eval/diagnostic";
import { readEvalConfig } from "../src/lib/eval/eval-config";
import { loadDataset } from "../src/lib/eval/files";
import { modelIdentity, promptIdentity, protocolIdentity } from "../src/lib/eval/identity";
import { EvalStore } from "../src/lib/eval/store";
import { createChatModel } from "../src/lib/llm/create-chat";

const status = (s: "complete" | "preview" | "stopped" | "failed", details: object = {}) => {
  console.log(`DIAGNOSTIC_STATUS ${JSON.stringify({ status: s, ...details })}`);
  process.exitCode = { complete: 0, preview: 0, stopped: 2, failed: 1 }[s];
};

try {
  await main();
} catch (err) {
  console.error(err instanceof Error ? err.message : String(err));
  status("failed", { error: err instanceof Error ? err.name : "Error" });
}

async function main() {
  const { values } = parseArgs({
    options: {
      "source-run": { type: "string" },
      model: { type: "string" },
      type: { type: "string", default: "procedural" },
      "max-generation-calls": { type: "string" },
      "stop-after-failures": { type: "string", default: "3" },
      yes: { type: "boolean", default: false },
    },
  });
  const sourceRun = values["source-run"];
  const model = values.model;
  if (!sourceRun || !model) throw new Error("--source-run and --model are required");
  const ceiling = Number(values["max-generation-calls"]);
  if (!Number.isInteger(ceiling) || ceiling < 1)
    throw new Error("--max-generation-calls N is required: the ceiling on generation calls");
  const overloadStopAfter = Number(values["stop-after-failures"]);
  if (!Number.isInteger(overloadStopAfter) || overloadStopAfter < 0)
    throw new Error("--stop-after-failures must be 0 (off) or a whole number");
  loadDotEnv();
  const app = readAppConfig();
  const evalConfig = readEvalConfig();
  if (app.answerProvider !== "anthropic" || !model.startsWith("claude-"))
    throw new Error("The diagnostic compares Anthropic answer models (ANSWER_PROVIDER=anthropic).");

  // ---- The frozen dataset and the cohort, fixed before any call -----------------------------
  const { items, lock } = await loadDataset();
  if (!lock) throw new Error("The dataset isn't frozen.");
  const drift = lockProblems(items, lock);
  if (drift.length) throw new Error(`The dataset no longer matches its lock: ${drift[0]!.message}`);
  const type = values.type as ItemType;
  const cohort = diagnosticCohort(items, type);
  if (!cohort.length) throw new Error(`No dev items of type ${type}`);

  const pool = new pg.Pool({ connectionString: app.databaseUrl, max: 3 });
  try {
    // ---- The source run: its identity, and each question's stored passages ------------------
    const store = new EvalStore(pool);
    const identity = await store.runIdentity(sourceRun);
    if (!identity) throw new Error(`No run ${sourceRun}`);
    if (identity.dataset !== lock.datasetHash)
      throw new Error("The source run used another dataset lock.");
    const stored = await store.answers(sourceRun);
    const pairs = cohort.map((item) => {
      const outcome = stored.get(item.id);
      if (outcome?.status !== "done" || !outcome.outcome?.sources.length)
        throw new Error(`The source run has no stored passages for ${item.id}.`);
      return { item, sources: outcome.outcome.sources, source: outcome.outcome };
    });

    // ---- One change: the model or the protocol ------------------------------------------------
    const chat = createChatModel({ ...app, answerModel: model });
    const protocol = answerProtocolFor(chat);
    const { changes, from, problems } = diagnosticChanges(identity, {
      model,
      settings: chat.settings,
      protocol,
    });
    if (problems.length) throw new Error(problems.join(" "));

    // ---- The budget --------------------------------------------------------------------------
    const budgetName = evalConfig.budgetName;
    const problem = paidBudgetProblem(budgetName, app.billing);
    if (problem) throw new Error(`EVAL_BUDGET_NAME: ${problem}`);
    const before = await LedgerBudget.status(pool, budgetName);
    if (!before) throw new Error(`No "${budgetName}" ledger row.`);
    if (before.stoppedReason)
      throw new Error(`"${budgetName}" is stopped: ${before.stoppedReason}`);

    console.log(
      `Cohort: all ${cohort.length} dev ${type} items, in dataset order: ${cohort.map((i) => i.id).join(", ")}.`,
    );
    console.log(
      `Source run ${sourceRun}: ${identity.answerModel.model}, protocol ${from!.id}. Now: ${model}, protocol ${protocol.id}; changed: ${changes.join(", ") || "nothing"}; every other setting the same. Stored passages reused; no retrieval, embedding or judge call.`,
    );
    console.log(
      `Ledger ${budgetName}: $${before.remainingUsd.toFixed(6)} of $${before.capUsd} left. Controls: at most ${ceiling} generation call(s) and ${ceiling} token count(s), retries included; the first 402 or 429 ends it.`,
    );
    if (!values.yes) {
      console.log("Preview only: nothing was sent. Add --yes to run.");
      status("preview", { cohort: cohort.length });
      return;
    }

    // ---- Run, then report -------------------------------------------------------------------
    const startedAt = new Date().toISOString();
    const result = await runAnswerDiagnostic(pairs, {
      chat,
      priceOf: pricingFor,
      budgetFor: () =>
        stackBudgets([new SpendGuard(app.requestCapUsd), new LedgerBudget(pool, budgetName)]),
      limits: {
        maxGenerationCalls: ceiling,
        maxTokenCountCalls: ceiling,
        stopOnStatus: stopStatusesFor(app.billing),
      },
      overloadStopAfter,
      log: console.log,
    });
    const after = await LedgerBudget.status(pool, budgetName);
    const validatorSource = await Promise.all(
      ["src/lib/citations/validate.ts", "src/lib/citations/markdown.ts"].map((f) =>
        readFile(f, "utf8"),
      ),
    );
    const protocolSource = await readFile("src/lib/answer/protocol.ts", "utf8");
    const git = (...args: string[]) => execFileSync("git", args, { encoding: "utf8" }).trim();
    const rows = pairs.map(({ item, sources, source }, n) => {
      const run = result.items[n]!;
      return {
        id: item.id,
        passagesSha256: passagesHash(sources),
        diagnostic: {
          status: run.status,
          ...(run.error && { error: run.error }),
          ...(run.outcome && {
            ...outcomeSummary(run.outcome, run.outcome.check),
            class: pairedClass(run.outcome),
          }),
        },
        source: { ...outcomeSummary(source, recheck(source)), class: pairedClass(source) },
      };
    });
    const tally = (classes: string[]) =>
      classes.reduce<Record<string, number>>((a, c) => ({ ...a, [c]: (a[c] ?? 0) + 1 }), {});
    const report = {
      schema: DIAGNOSTIC_SCHEMA,
      kind: "answer-diagnostic",
      qualifiedEvidence: false,
      note:
        "A diagnostic, not a baseline: one cohort answered again from the source run's stored " +
        "passages, with one change (the model or the answer protocol). Citation structure and " +
        "generation reliability only; no judge, so no semantic correctness. Timings are " +
        "observations, not a benchmark; costs are list prices.",
      changes,
      startedAt,
      finishedAt: new Date().toISOString(),
      git: { commit: git("rev-parse", "HEAD"), dirty: git("status", "--porcelain") !== "" },
      dataset: lock.datasetHash,
      sourceRun: {
        id: sourceRun,
        answerModel: identity.answerModel,
        prompt: identity.prompt,
        protocol: from!.id,
      },
      prompt: promptIdentity(protocol),
      protocol: {
        id: protocol.id,
        fingerprint: protocolIdentity(protocol),
        code: { sha256: sha256(protocolSource), file: "protocol.ts" },
      },
      validator: {
        sha256: sha256(validatorSource.join("\n---\n")),
        files: ["validate.ts", "markdown.ts"],
      },
      model: modelIdentity(chat),
      cohort: { split: "dev", type, ids: cohort.map((i) => i.id) },
      limits: {
        maxGenerationCalls: ceiling,
        maxTokenCountCalls: ceiling,
        perRequestCapUsd: app.requestCapUsd,
      },
      calls: result.calls,
      stoppedBy: result.stoppedBy,
      ledger: { name: budgetName, before, after },
      totals: {
        diagnostic: tally(rows.map((r) => r.diagnostic.class ?? r.diagnostic.status)),
        source: tally(rows.map((r) => r.source.class)),
      },
      items: rows,
    };
    const dir = path.join("results", "diagnostics");
    await mkdir(dir, { recursive: true });
    const change = changes.includes("protocol") ? `-${protocol.id}` : "";
    const file = path.join(
      dir,
      `${startedAt.replace(/[:.]/g, "-")}-answers-${type}-${model}${change}.json`,
    );
    await writeFile(file, JSON.stringify(report, null, 2) + "\n");
    console.log(
      `Sent ${result.calls.generation} generation call(s) and ${result.calls.tokenCount} token count(s) (ceiling ${ceiling} each).`,
    );
    if (result.stoppedBy) console.log(`Stopped: ${result.stoppedBy}`);
    console.log(
      `${model}: ${JSON.stringify(report.totals.diagnostic)}; source: ${JSON.stringify(report.totals.source)}.`,
    );
    console.log(`Wrote ${file}`);
    const unattempted = result.items.filter((i) => i.status === "unattempted").length;
    status(unattempted ? "stopped" : "complete", {
      file,
      calls: result.calls,
      stoppedBy: result.stoppedBy,
      unattempted,
    });
  } finally {
    await pool.end();
  }
}
