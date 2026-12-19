// Offline recovery of unusable verdicts from replies a judge-reply diagnostic captured privately
// (M4-PLAN). Each capture is checked against its run, item, judge, stored grading input,
// served model, normal finish, and everything the diagnostic report recorded about it, then read
// under the current parser policy. It calls no provider and reserves or settles nothing: those
// calls were charged when they were made. Verdict values are never printed.
//   npm run eval:judge-recover -- --run <id> --judge <id> --report <file> --items d024,h016
//   ... --yes   saves the recovered verdicts (each replacing its error record, which it keeps)
// The last line is `JUDGE_RECOVERY_STATUS {...}`; exit 0 when every item recovered or a preview
// passed, 2 when any item can't be recovered (nothing is saved then), 1 on a failure.
import { existsSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import pg from "pg";
import { readAppConfig } from "../src/lib/config";
import { LedgerBudget } from "../src/lib/cost/ledger";
import { loadDotEnv } from "../src/lib/env";
import { lockProblems } from "../src/lib/eval/dataset";
import { readEvalConfig } from "../src/lib/eval/eval-config";
import { loadDataset } from "../src/lib/eval/files";
import {
  CURRENT_PARSER,
  judgeId,
  judgeInputFor,
  judgeInputHash,
  parserPolicyIdentity,
  rubricFor,
} from "../src/lib/eval/judge";
import type { CapturedReply } from "../src/lib/eval/judge-diagnostic";
import { createJudgeChat } from "../src/lib/eval/judge-model";
import {
  checkCapture,
  recordSha256,
  recoveredRecord,
  type DiagnosticReport,
} from "../src/lib/eval/judge-recovery";
import { fileSha256 } from "../src/lib/eval/label-files";
import { EvalStore } from "../src/lib/eval/store";

const status = (s: "complete" | "preview" | "blocked" | "failed", details: object = {}) => {
  console.log(`JUDGE_RECOVERY_STATUS ${JSON.stringify({ status: s, ...details })}`);
  process.exitCode = { complete: 0, preview: 0, blocked: 2, failed: 1 }[s];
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
      report: { type: "string" },
      items: { type: "string" },
      yes: { type: "boolean", default: false },
    },
  });
  const runId = values.run;
  const expectedJudge = values.judge;
  const reportFile = values.report?.split(path.sep).join("/");
  const itemIds = (values.items ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (!runId || !expectedJudge || !reportFile || !itemIds.length)
    throw new Error("--run, --judge, --report and --items are required");
  loadDotEnv();
  const app = readAppConfig();
  const evalConfig = readEvalConfig();
  const pool = new pg.Pool({ connectionString: app.databaseUrl, max: 3 });
  try {
    const chat = createJudgeChat(evalConfig, {
      geminiTier: app.geminiTier,
      timeoutMs: app.timeoutMs,
      pool,
    });
    const judge = { chat, rubric: rubricFor(evalConfig.rubric), parser: CURRENT_PARSER };
    // Recovery reads free-text replies under a parser policy. A schema judge's replies are read
    // by its protocol alone, when they arrive, and never recovered under another parser.
    if (judge.rubric.protocol)
      throw new Error(
        `Rubric ${judge.rubric.version}'s replies are read by ${judge.rubric.protocol} only; nothing is recovered.`,
      );
    const key = judgeId(judge);
    if (key !== expectedJudge)
      throw new Error(
        `The configured judge is ${key.slice(0, 8)}…, not ${expectedJudge.slice(0, 8)}…`,
      );
    const { items, lock } = await loadDataset();
    if (!lock || lockProblems(items, lock).length)
      throw new Error("The dataset isn't frozen or no longer matches its lock.");

    const report = JSON.parse(await readFile(reportFile, "utf8")) as DiagnosticReport;
    const reportSha256 = (await fileSha256(reportFile))!;
    const captureDir = report.privateCaptures.replace(/\/? \(gitignored\)$/, "");
    const store = new EvalStore(pool);
    const answers = await store.answers(runId);
    const judgments = await store.judgments(runId, key);

    const checked = await Promise.all(
      itemIds.map(async (itemId) => {
        const item = items.find((i) => i.id === itemId && i.split === "dev");
        const outcome = answers.get(itemId)?.outcome;
        const errorRecord = (judgments.get(itemId) ?? []).find((j) => j.status === "error");
        const captureFile = `${captureDir}/${itemId}-attempt-1.json`;
        if (!item || outcome?.kind !== "answer")
          return { itemId, problems: ["no stored dev answer"] };
        if (!errorRecord) return { itemId, problems: ["no unusable verdict to recover"] };
        if (!existsSync(captureFile)) return { itemId, problems: ["no captured reply"] };
        const capture = JSON.parse(await readFile(captureFile, "utf8")) as CapturedReply;
        const input = judgeInputFor(item, outcome, judge.rubric);
        const result = checkCapture({
          capture,
          report,
          runId,
          itemId,
          judgeKey: key,
          judgeModel: chat.model,
          storedInputHash: errorRecord.inputHash,
          input,
          inputHash: judgeInputHash(input),
          rubric: judge.rubric,
          policy: CURRENT_PARSER,
        });
        const captureSha256 = (await fileSha256(captureFile))!;
        if (!result.ok) return { itemId, problems: result.problems };
        return {
          itemId,
          problems: [],
          ready: { result, capture, captureFile, captureSha256, errorRecord },
        };
      }),
    );
    const policy = { id: CURRENT_PARSER.id, fingerprint: parserPolicyIdentity(CURRENT_PARSER) };
    console.log(
      `Run ${runId.slice(0, 8)}…, judge ${key.slice(0, 8)}…, parser policy ${policy.id} ` +
        `(${policy.fingerprint.slice(0, 8)}…), report ${reportFile} (${reportSha256.slice(0, 8)}…).`,
    );
    for (const c of checked)
      console.log(
        `${c.itemId}: ${c.ready ? `verified; readable via the ${c.ready.result.path} path` : `can't recover: ${c.problems.join("; ")}`}`,
      );
    const blocked = checked.filter((c) => c.problems.length);
    if (blocked.length) {
      status("blocked", { blocked: blocked.map((c) => c.itemId) });
      return;
    }
    if (!values.yes) {
      console.log("Preview only: nothing was saved. Add --yes to recover.");
      status("preview", { items: checked.length });
      return;
    }

    // ---- Save, then record provenance (no verdict values) ------------------------------------
    const ledgerName = evalConfig.budgetName;
    const ledgerBefore = await LedgerBudget.status(pool, ledgerName);
    const at = new Date();
    const saved = [];
    for (const c of checked) {
      const { result, capture, captureFile, captureSha256, errorRecord } = c.ready!;
      const record = recoveredRecord({
        capture,
        captureFile,
        captureSha256,
        reportFile,
        reportSha256,
        verdict: result.verdict,
        path: result.path,
        policy: CURRENT_PARSER,
        reported: result.reported,
        supersedes: errorRecord,
        at,
      });
      await store.saveJudgment(runId, c.itemId, key, record);
      const stored = await store.judgmentFor(runId, c.itemId, key, record.inputHash);
      if (stored?.status !== "done" || stored.recovery?.capture.sha256 !== captureSha256)
        throw new Error(`${c.itemId}: the recovered verdict wasn't saved`);
      saved.push({
        item: c.itemId,
        inputHash: record.inputHash,
        path: result.path,
        capture: { file: captureFile, sha256: captureSha256, capturedAt: capture.capturedAt },
        superseded: {
          status: errorRecord.status,
          error: errorRecord.error ?? null,
          sha256: recordSha256(errorRecord),
        },
        generationAttempts: record.generationAttempts,
        tokenCountAttempts: record.tokenCountAttempts,
        usage: record.usage,
        costUsd: record.costUsd,
        guardCountedUsd: record.countedUsd,
      });
      console.log(`${c.itemId}: recovered (${result.path} path); its error record is kept inside.`);
    }
    const ledgerAfter = await LedgerBudget.status(pool, ledgerName);
    const out = {
      kind: "judge-verdict-recovery",
      qualifiedEvidence: false,
      note:
        "Verdicts recovered offline from privately captured replies, under the recorded parser " +
        "policy. Nothing was called, reserved or settled: the diagnostic's calls were charged when " +
        "made. No reply text or verdict value is recorded here.",
      at: at.toISOString(),
      run: runId,
      judge: key,
      parserPolicy: policy,
      report: { file: reportFile, sha256: reportSha256 },
      items: saved,
      ledger: {
        name: ledgerName,
        before: ledgerBefore,
        after: ledgerAfter,
        unchanged:
          ledgerBefore?.spentUsd === ledgerAfter?.spentUsd &&
          ledgerBefore?.settledCalls === ledgerAfter?.settledCalls,
      },
    };
    const dir = path.join("results", "trials");
    await mkdir(dir, { recursive: true });
    const file = path.join(dir, `${at.toISOString().replace(/[:.]/g, "-")}-verdict-recovery.json`);
    await writeFile(file, JSON.stringify(out, null, 2) + "\n");
    console.log(`Wrote ${file}.`);
    status("complete", { file, recovered: saved.length });
  } finally {
    await pool.end();
  }
}
