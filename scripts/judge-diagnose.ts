// The judge-reply diagnostic (M4-PLAN): the production judge asked again, once, on the
// stored grading inputs of answers whose verdict was unusable, to see why. Each item gets at most
// one generation call and one token count (so no provider or malformed-reply retry), under the
// shared ceiling N and the paid 402/429 stop. Each reply's exact text is kept privately under
// notes/judge-diagnostics/ (gitignored); the report in results/diagnostics/ holds structure,
// calls and costs only. It saves no judgment and isn't eval evidence.
//   npm run eval:judge-diagnose -- --run <id> --judge <id> --items d024,h016 --max-generation-calls 2
//   ... --yes   sends; without --yes it only previews (no call)
// The last line is `JUDGE_DIAGNOSTIC_STATUS {...}`; exit 0 when every item replied or a preview,
// 2 when a stop or an error left one without a reply, 1 on a failure to start.
import { execFileSync } from "node:child_process";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import pg from "pg";
import { billingTierFor, paidBudgetProblem, readAppConfig } from "../src/lib/config";
import { stopStatusesFor } from "../src/lib/cost/dispatch-gate";
import { LedgerBudget } from "../src/lib/cost/ledger";
import { pricingFor } from "../src/lib/cost/pricing";
import { SpendGuard, stackBudgets } from "../src/lib/cost/spend-guard";
import { loadDotEnv } from "../src/lib/env";
import { lockProblems } from "../src/lib/eval/dataset";
import { readEvalConfig } from "../src/lib/eval/eval-config";
import { loadDataset } from "../src/lib/eval/files";
import {
  judgeId,
  judgeIdentity,
  judgeInputFor,
  judgeInputHash,
  rubricFor,
} from "../src/lib/eval/judge";
import {
  CAPTURE_ROOT,
  JUDGE_DIAGNOSTIC_SCHEMA,
  runJudgeDiagnostic,
  saveCapture,
  type DiagnosticTarget,
} from "../src/lib/eval/judge-diagnostic";
import { createJudgeChat } from "../src/lib/eval/judge-model";
import { judgeCeilingProblem } from "../src/lib/eval/validation";
import { EvalStore } from "../src/lib/eval/store";

const status = (s: "complete" | "preview" | "stopped" | "failed", details: object = {}) => {
  console.log(`JUDGE_DIAGNOSTIC_STATUS ${JSON.stringify({ status: s, ...details })}`);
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
      run: { type: "string" },
      judge: { type: "string" },
      items: { type: "string" },
      "max-generation-calls": { type: "string" },
      yes: { type: "boolean", default: false },
    },
  });
  const runId = values.run;
  const expectedJudge = values.judge;
  const itemIds = (values.items ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (!runId || !expectedJudge || !itemIds.length)
    throw new Error("--run, --judge and --items are required");
  const setting = values["max-generation-calls"];
  const ceiling = setting === undefined ? undefined : Number(setting);
  loadDotEnv();
  const app = readAppConfig();
  const evalConfig = readEvalConfig();
  const billing = billingTierFor(evalConfig.judgeProvider, app.geminiTier);
  const ceilingProblem = judgeCeilingProblem(billing, ceiling);
  if (ceilingProblem) throw new Error(`${ceilingProblem}. Nothing was sent.`);

  const pool = new pg.Pool({ connectionString: app.databaseUrl, max: 3 });
  try {
    // ---- The unchanged production judge, and the exact stored inputs ------------------------
    const judge = {
      chat: createJudgeChat(evalConfig, {
        geminiTier: app.geminiTier,
        timeoutMs: app.timeoutMs,
        pool,
      }),
      rubric: rubricFor(evalConfig.rubric),
    };
    const key = judgeId(judge);
    if (key !== expectedJudge)
      throw new Error(
        `The configured judge is ${key.slice(0, 8)}…, not ${expectedJudge.slice(0, 8)}…. Nothing was sent.`,
      );
    const { items, lock } = await loadDataset();
    if (!lock) throw new Error("The dataset isn't frozen.");
    const drift = lockProblems(items, lock);
    if (drift.length)
      throw new Error(`The dataset no longer matches its lock: ${drift[0]!.message}`);
    const store = new EvalStore(pool);
    const identity = await store.runIdentity(runId);
    if (!identity) throw new Error(`No run ${runId}`);
    const answers = await store.answers(runId);
    const judgments = await store.judgments(runId, key);
    const targets: DiagnosticTarget[] = itemIds.map((id) => {
      const item = items.find((i) => i.id === id && i.split === "dev");
      const outcome = answers.get(id)?.outcome;
      if (!item || answers.get(id)?.status !== "done" || outcome?.kind !== "answer")
        throw new Error(`${id} has no stored dev answer in run ${runId}`);
      const stored = (judgments.get(id) ?? []).find((j) => j.status === "error");
      if (!stored) throw new Error(`${id} has no unusable verdict under this judge to diagnose`);
      const input = judgeInputFor(item, outcome, judge.rubric);
      const inputHash = judgeInputHash(input);
      if (inputHash !== stored.inputHash)
        throw new Error(`${id}'s grading input isn't the stored one: nothing was sent`);
      return { itemId: id, input, inputHash };
    });

    // ---- The budget --------------------------------------------------------------------------
    const budgetName = evalConfig.budgetName;
    const budgetProblem = paidBudgetProblem(budgetName, billing);
    if (budgetProblem) throw new Error(`EVAL_BUDGET_NAME: ${budgetProblem}`);
    const before = await LedgerBudget.status(pool, budgetName);
    if (!before) throw new Error(`No "${budgetName}" ledger row.`);
    if (before.stoppedReason)
      throw new Error(`"${budgetName}" is stopped: ${before.stoppedReason}`);

    console.log(
      `Run ${runId.slice(0, 8)}…, judge ${key.slice(0, 8)}… (rubric ${judge.rubric.version}, as configured): ` +
        targets.map((t) => `${t.itemId} (stored input ${t.inputHash.slice(0, 8)}…)`).join(", ") +
        ".",
    );
    console.log(
      `Ledger ${budgetName}: $${before.remainingUsd.toFixed(6)} of $${before.capUsd} left. Controls: one generation call and one token count per item; at most ${ceiling ?? "unlimited"} of each in all, retries included; ${billing === "paid" ? "the first 402 or 429 ends it" : "free tier"}. Replies are kept privately under ${CAPTURE_ROOT}/ and never printed; no judgment is saved.`,
    );
    if (!values.yes) {
      console.log("Preview only: nothing was sent. Add --yes to run.");
      status("preview", { items: targets.length });
      return;
    }

    // ---- Run, then report (structure only) ----------------------------------------------------
    const startedAt = new Date().toISOString();
    const stamp = startedAt.replace(/[:.]/g, "-");
    const captureDir = path.join(CAPTURE_ROOT, stamp);
    const controller = new AbortController();
    process.once("SIGINT", () => controller.abort(new Error("cancelled")));
    const result = await runJudgeDiagnostic(targets, {
      judge,
      runId,
      budgetFor: () =>
        stackBudgets([
          new SpendGuard(evalConfig.requestCapUsd),
          new LedgerBudget(pool, budgetName),
        ]),
      priceOf: pricingFor,
      limits: {
        stopOnStatus: stopStatusesFor(billing),
        ...(ceiling !== undefined && { maxGenerationCalls: ceiling, maxTokenCountCalls: ceiling }),
      },
      save: (reply) => saveCapture(captureDir, reply),
      signal: controller.signal,
    });
    const after = await LedgerBudget.status(pool, budgetName);
    const git = (...args: string[]) => execFileSync("git", args, { encoding: "utf8" }).trim();
    const report = {
      schema: JUDGE_DIAGNOSTIC_SCHEMA,
      kind: "judge-reply-diagnostic",
      qualifiedEvidence: false,
      note:
        "A diagnostic, not a judgment: the unchanged judge asked once more on stored grading inputs " +
        "whose verdicts were unusable. Structure, calls and costs only; the replies themselves are " +
        "kept privately and never reported, and no verdict was saved. List prices, not billed amounts.",
      startedAt,
      finishedAt: new Date().toISOString(),
      git: { commit: git("rev-parse", "HEAD"), dirty: git("status", "--porcelain") !== "" },
      run: runId,
      judge: { id: key, ...judgeIdentity(judge) },
      privateCaptures: `${captureDir.split(path.sep).join("/")}/ (gitignored)`,
      limits: { perItem: { generation: 1, tokenCount: 1 }, shared: ceiling ?? null },
      calls: result.calls,
      stoppedBy: result.stoppedBy,
      ledger: { name: budgetName, before, after },
      items: result.items,
    };
    const dir = path.join("results", "diagnostics");
    await mkdir(dir, { recursive: true });
    const file = path.join(dir, `${stamp}-judge-replies.json`);
    await writeFile(file, JSON.stringify(report, null, 2) + "\n");
    for (const item of result.items) {
      const shapes = item.replies.map((r) => r.structure.category).join(", ") || "no reply";
      console.log(
        `${item.itemId}: ${item.status} (${shapes})${item.error ? `; ${item.error}` : ""}`,
      );
    }
    console.log(
      `Sent ${result.calls.generation} generation call(s) and ${result.calls.tokenCount} token count(s). Wrote ${file}.`,
    );
    const missing = result.items.filter((i) => i.status !== "replied").length;
    status(missing ? "stopped" : "complete", {
      file,
      calls: result.calls,
      stoppedBy: result.stoppedBy,
      withoutReply: missing,
    });
  } finally {
    await pool.end();
  }
}
