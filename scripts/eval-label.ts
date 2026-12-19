// Blind human labels for judge validation, in rounds (SPEC §5.4). Never shows judge output.
//   npm run eval:label -- prepare --run <runId>   round 1 from Phase A's answers (no calls)
//   npm run eval:label -- revise                  after a failed round, with EVAL_RUBRIC set to the
//                                                 revised rubric: the next round (no calls)
//   npm run eval:label -- transition-judge --reason "<why>" --scope "<what was authorized>"
//                                                 [--authorized-on YYYY-MM-DD]
//                                                 binds the latest round to the configured judge
//                                                 from now on (no calls): an append-only record
//                                                 for the unchanged packet; the earlier judge's
//                                                 verdicts don't carry over
//   npm run eval:label -- judge [--max-generation-calls N] [--yes]
//                                                 the latest round's pending calibration verdicts
//                                                 (judge calls on EVAL_JUDGE_PROVIDER); its real
//                                                 tasks are Phase A's. A paid judge needs the
//                                                 ceiling N, on generation calls and on token
//                                                 counts, retries included; its first 402 or 429
//                                                 stops it, and a 400 too for the schema judge.
//                                                 Without --yes it previews (no call). The judge
//                                                 must be the one the round is bound to now.
//                                                 Every reply is kept privately, and any error
//                                                 record it may replace goes first into a private
//                                                 history, under notes/judge-diagnostics/.
//   npm run eval:label -- restart --reason "<why>" --exposure aggregate-only|per-item
//                                                 [--authorized-on YYYY-MM-DD] [--yes]
//                                                 replaces the latest failed round's human
//                                                 annotations with a new round: the same exact
//                                                 inputs and judge, a fresh label for every task,
//                                                 and the stored verdicts reused. --exposure is
//                                                 the maintainer's own answer. Without --yes it previews.
//                                                 No call, and no other round's files change.
//   npm run eval:label                            label the latest round: a tutorial, one decision
//                                                 at a time, saved as you go, reviewed, then
//                                                 submit. Stop any time; the same command resumes.
//   npm run eval:label -- status                  progress, as counts only
// Labeling and status need no key or database and can't reach a provider: they run before any
// service exists. Commit the labels once submitted, then run npm run eval:agreement -- --round N.
import path from "node:path";
import { createInterface } from "node:readline";
import { parseArgs } from "node:util";
import pg from "pg";
import { stdin, stdout } from "node:process";
import { billingTierFor, paidBudgetProblem, readAppConfig } from "../src/lib/config";
import { LedgerBudget } from "../src/lib/cost/ledger";
import { pricingFor } from "../src/lib/cost/pricing";
import {
  DispatchGate,
  stopStatusesFor,
  stopStatusesWithSchema,
} from "../src/lib/cost/dispatch-gate";
import {
  CURRENT_PARSER,
  judgeId,
  judgeParser,
  parserFor,
  parserPolicyIdentity,
} from "../src/lib/eval/judge";
import { unverifiedLimits } from "../src/lib/cost/quota";
import { SpendGuard, stackBudgets } from "../src/lib/cost/spend-guard";
import { loadDotEnv } from "../src/lib/env";
import { readEvalConfig } from "../src/lib/eval/eval-config";
import { loadDataset } from "../src/lib/eval/files";
import { rubricFor, type Judge } from "../src/lib/eval/judge";
import { appendHistory, CAPTURE_ROOT, saveCapture } from "../src/lib/eval/judge-diagnostic";
import { createJudgeChat } from "../src/lib/eval/judge-model";
import { loadRounds, roundPaths, tasksToLabel } from "../src/lib/eval/label-files";
import {
  draftFile,
  draftProgress,
  lockDraft,
  runLabeling,
  writeLabels,
} from "../src/lib/eval/labeling-session";
import { EvalStore } from "../src/lib/eval/store";
import {
  judgeCalibration,
  judgeCeilingProblem,
  pendingCalibration,
  prepareRound,
  restartRound,
  reviseRound,
  roundBinding,
  verdictItem,
  writeJudgeTransition,
  writeParserAmendment,
} from "../src/lib/eval/validation";

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    run: { type: "string" },
    yes: { type: "boolean", default: false },
    "max-generation-calls": { type: "string" },
    reason: { type: "string" },
    scope: { type: "string" },
    exposure: { type: "string" },
    "authorized-on": { type: "string" },
  },
});
const ceilingSetting = values["max-generation-calls"];
const ceiling = ceilingSetting === undefined ? undefined : Number(ceilingSetting);
loadDotEnv();
const command = positionals[0] ?? "label";
try {
  if (command === "label" || command === "status") await labeling();
  else await administer();
} catch (err) {
  console.error(err instanceof Error ? err.message : String(err));
  process.exitCode = 1;
}

/** Labeling and its progress. No config, database, key or provider client exists here. */
async function labeling() {
  const round = (await loadRounds()).at(-1);
  if (!round) throw new Error("No round yet: run prepare first.");
  const todo = tasksToLabel(round);
  const paths = roundPaths(round.round);
  const draft = draftFile(round.round);
  if (command === "status") {
    // Counts only: an answer is never shown, here or in anything this prints.
    const progress = todo.length
      ? draftProgress(draft, todo)
      : { decisions: 0, answered: 0, ignored: 0 };
    console.log(
      JSON.stringify({
        round: round.round,
        tasks: round.packet.tasks.length,
        tasksToLabel: todo.length,
        submittedLabels: round.labels.length,
        ...progress,
      }),
    );
    return;
  }
  const rl = createInterface({ input: stdin, output: stdout });
  const lines = rl[Symbol.asyncIterator]();
  const release = lockDraft(draft);
  try {
    const restart = round.packet.restarts;
    const end = await runLabeling({
      round: round.round,
      tasks: todo,
      draft,
      submit: async (labels) => writeLabels(paths.labels, labels),
      ...(restart && {
        intro: `Round ${round.round} replaces round ${restart.round}'s annotations. Those labels aren't used here, and every task is labeled afresh. No judge output is shown.`,
      }),
      io: {
        write: (text) => stdout.write(text),
        ask: async (prompt) => {
          rl.setPrompt(prompt);
          rl.prompt();
          const next = await lines.next();
          return next.done ? null : (next.value as string);
        },
      },
    });
    if (end === "submitted")
      console.log(
        `Saved to ${paths.labels.split(path.sep).join("/")}. Next: commit that file, then npm run eval:agreement -- --round ${round.round}.`,
      );
  } finally {
    release();
    rl.close();
  }
}

/** Everything else: the commands that need the database or the judge's configuration. */
async function administer() {
  const app = readAppConfig();
  const evalConfig = readEvalConfig();
  const pool = new pg.Pool({ connectionString: app.databaseUrl, max: 3 });
  const store = new EvalStore(pool);
  // The judge on its own provider, with that provider's key (EVAL_JUDGE_PROVIDER).
  const judge: Judge = {
    chat: createJudgeChat(evalConfig, {
      geminiTier: app.geminiTier,
      timeoutMs: app.timeoutMs,
      pool,
    }),
    rubric: rubricFor(evalConfig.rubric),
    parser: parserFor(rubricFor(evalConfig.rubric)),
  };
  const judgeBilling = billingTierFor(evalConfig.judgeProvider, app.geminiTier);

  try {
    const latest = async () => {
      const round = (await loadRounds()).at(-1);
      if (!round) throw new Error("No round yet: run prepare first.");
      return round;
    };
    if (command === "prepare" || command === "revise") {
      if (command === "prepare" && !values.run)
        throw new Error("prepare needs --run <runId> (Phase A: the baseline dev run)");
      const { items } = await loadDataset();
      const packet =
        command === "prepare"
          ? await prepareRound({ store, judge, items, runId: values.run! })
          : await reviseRound({ store, judge, items });
      const calibration = packet.tasks.filter((t) => t.calibration).length;
      const toLabel = packet.tasks.filter((t) => !t.reused).length;
      console.log(
        `Wrote ${roundPaths(packet.round).packet}: round ${packet.round}, rubric ${packet.rubric}, ` +
          `${packet.tasks.length - calibration} answers + ${calibration} calibration tasks; ${toLabel} to label.`,
      );
    } else if (command === "amend-parser") {
      // Records the latest round's parser-policy amendment (once, before its agreement): the
      // current policy, bound to the round's packet and judge. The packet isn't touched.
      const { round, packet } = await latest();
      if (judgeId(judge) !== packet.judgeId)
        throw new Error(`The configured judge isn't round ${round}'s. Nothing was written.`);
      const amendment = await writeParserAmendment(round, CURRENT_PARSER, {
        reason: values.reason ?? "",
        authorizedOn: values["authorized-on"] ?? new Date().toISOString().slice(0, 10),
      });
      console.log(
        `Wrote ${roundPaths(round).parserPolicy}: round ${round}'s verdicts are read under ` +
          `${amendment.policy.id} (${amendment.policy.fingerprint.slice(0, 8)}…), bound to packet ` +
          `${amendment.packetSha256.slice(0, 8)}… and judge ${amendment.judgeId.slice(0, 8)}….`,
      );
    } else if (command === "restart") {
      // Replaces the latest failed round's annotations. It writes one new packet and calls nothing.
      const { exposure, reason } = values;
      if (exposure !== "aggregate-only" && exposure !== "per-item")
        throw new Error(
          "restart needs --exposure aggregate-only|per-item: Aditya's own answer on what was seen. Nothing was written.",
        );
      if (!reason) throw new Error("restart needs --reason. Nothing was written.");
      const today = new Date().toISOString().slice(0, 10);
      const { items } = await loadDataset();
      const { packet, reusedVerdicts } = await restartRound({
        store,
        judge,
        items,
        reason,
        authorizedOn: values["authorized-on"] ?? today,
        exposure: { statement: exposure, answeredOn: today },
        dryRun: !values.yes,
      });
      const restart = packet.restarts!;
      console.log(
        `Round ${packet.round} would replace round ${restart.round}'s annotations: ${packet.tasks.length} tasks, ` +
          `every one needing a fresh label, 0 labels reused; ${reusedVerdicts} stored verdict(s) reused for ` +
          `exact inputs under judge ${restart.binding.judgeId.slice(0, 8)}… (rubric ${restart.binding.rubric}, ` +
          `${restart.binding.parserPolicy.id}); 0 provider calls.`,
      );
      console.log(
        values.yes
          ? `Wrote ${roundPaths(packet.round).packet}. Commit it, then run npm run eval:label.`
          : "Preview only: nothing was written. Add --yes to write the new round.",
      );
    } else if (command === "transition-judge") {
      // Binds the latest round to the configured judge from now on: an append-only record for the
      // unchanged packet. No call; the earlier judge's verdicts don't carry over.
      const { round } = await latest();
      if (!values.reason || !values.scope)
        throw new Error("transition-judge needs --reason and --scope. Nothing was written.");
      const transition = await writeJudgeTransition(round, judge, {
        reason: values.reason,
        authorization: {
          on: values["authorized-on"] ?? new Date().toISOString().slice(0, 10),
          scope: values.scope,
        },
      });
      console.log(
        `Wrote ${roundPaths(round).judgeTransition(transition.sequence)}: round ${round}'s verdicts now come from judge ` +
          `${transition.to.judgeId.slice(0, 8)}… (rubric ${transition.to.rubric}, ${transition.to.parserPolicy.id} ` +
          `${transition.to.parserPolicy.fingerprint.slice(0, 8)}…), not ${transition.from.judgeId.slice(0, 8)}… ` +
          `(rubric ${transition.from.rubric}, ${transition.from.parserPolicy.id}); packet ` +
          `${transition.packetSha256.slice(0, 8)}… unchanged, after ${transition.follows.file} (${transition.follows.sha256.slice(0, 8)}…).`,
      );
    } else if (command === "judge") {
      const { packet, round } = await latest();
      // The judge the round is bound to now (packet, amendment, transitions) must be this one, and
      // read its replies under the same policy.
      const binding = await roundBinding(round);
      if (binding.problems.length)
        throw new Error(
          `Round ${round}'s judge binding isn't usable: ${binding.problems.join("; ")}. Nothing was sent.`,
        );
      const policy = judgeParser(judge);
      const key = judgeId(judge);
      if (key !== binding.judgeId)
        throw new Error(
          `The configured judge (${key.slice(0, 8)}…, rubric ${judge.rubric.version}) isn't the one round ` +
            `${round} is bound to (${binding.judgeId.slice(0, 8)}…, rubric ${binding.rubric}). Nothing was sent.`,
        );
      if (
        policy.id !== binding.parserPolicy.id ||
        parserPolicyIdentity(policy) !== binding.parserPolicy.fingerprint
      )
        throw new Error(
          `Round ${round}'s verdicts are read under ${binding.parserPolicy.id}, not the judge's ${policy.id}: ` +
            "record the amendment or judge transition first. Nothing was sent.",
        );
      const pending = await pendingCalibration(packet, store, key);
      const calibration = packet.tasks.filter((t) => t.calibration).length;
      const ledgerBefore = await LedgerBudget.status(pool, evalConfig.budgetName);
      console.log(
        `Round ${packet.round}, judge ${key.slice(0, 8)}… (rubric ${binding.rubric}, ${policy.id} ` +
          `${binding.parserPolicy.fingerprint.slice(0, 8)}…; packet ${binding.packetSha256?.slice(0, 8)}…, ` +
          `${binding.transitions.length} judge transition(s); matches the round's binding): ` +
          `${pending.length} of ${calibration} calibration verdict(s) pending (one judge call each, plus retries).`,
      );
      console.log(
        `Ledger ${evalConfig.budgetName}: ` +
          (ledgerBefore
            ? `$${ledgerBefore.remainingUsd.toFixed(6)} of $${ledgerBefore.capUsd} left`
            : "missing") +
          `. Controls: ${ceiling === undefined ? "no call ceiling" : `at most ${ceiling} generation call(s) and ${ceiling} token count(s), retries included`}` +
          `${judgeBilling === "paid" ? `; the first ${judge.rubric.protocol ? "400, 402 or 429" : "402 or 429"} ends it` : ""}.`,
      );
      const unverified =
        evalConfig.judgeProvider === "gemini"
          ? unverifiedLimits(evalConfig.judgeModel, app.geminiTier)
          : null;
      const ceilingProblem = judgeCeilingProblem(judgeBilling, ceiling);
      for (const problem of [unverified, ceilingProblem].filter(Boolean))
        console.log(`Can't run yet: ${problem}.`);
      const status = (s: string, details: object) =>
        console.log(`LABEL_JUDGE_STATUS ${JSON.stringify({ status: s, ...details })}`);
      if (!values.yes) {
        console.log("Preview only: nothing was sent. Add --yes to run.");
        status("preview", { pending: pending.length, calibration });
      } else if (unverified || ceilingProblem) {
        throw new Error(`${unverified ?? ceilingProblem}. Nothing was sent.`);
      } else {
        const budgetProblem = paidBudgetProblem(evalConfig.budgetName, judgeBilling);
        if (budgetProblem) throw new Error(`EVAL_BUDGET_NAME: ${budgetProblem}. Nothing was sent.`);
        const ledger = new LedgerBudget(pool, evalConfig.budgetName);
        const gate = new DispatchGate({
          stopOnStatus: (judge.rubric.protocol ? stopStatusesWithSchema : stopStatusesFor)(
            judgeBilling,
          ),
          ...(ceiling !== undefined && {
            maxGenerationCalls: ceiling,
            maxTokenCountCalls: ceiling,
          }),
        });
        // Every reply is kept privately (notes/, gitignored) before its verdict is used, failures
        // included; the error records a retry may replace go first into a private history. Only
        // the folder's path and counts are printed.
        const stamp = new Date().toISOString().replace(/[:.]/g, "-");
        const captureDir = path.join(CAPTURE_ROOT, `${stamp}-calibration-round-${round}`);
        const replaced: object[] = [];
        for (const task of pending) {
          const existing = await store.judgmentFor(
            packet.runId,
            verdictItem(task),
            key,
            task.inputHash,
          );
          if (existing)
            replaced.push({
              preservedAt: new Date().toISOString(),
              runId: packet.runId,
              taskId: task.id,
              itemId: verdictItem(task),
              judgeId: key,
              inputHash: task.inputHash,
              record: existing,
            });
        }
        if (replaced.length) await appendHistory(captureDir, replaced);
        const parserPolicy = { id: policy.id, fingerprint: parserPolicyIdentity(policy) };
        let captured = 0;
        // Ctrl+C cancels the call in flight (counted at its reservation) and stops cleanly.
        const controller = new AbortController();
        process.once("SIGINT", () => controller.abort(new Error("cancelled")));
        const result = await judgeCalibration(packet, {
          pool,
          store,
          judge: { ...judge, chat: gate.wrap(judge.chat) },
          budgetFor: () => stackBudgets([new SpendGuard(evalConfig.requestCapUsd), ledger]),
          priceOf: pricingFor,
          refusalFor: (operation) => gate.refusalFor(operation),
          signal: controller.signal,
          binding,
          capture: async (task, reply) => {
            await saveCapture(captureDir, {
              ...reply,
              capturedAt: new Date().toISOString(),
              runId: packet.runId,
              itemId: verdictItem(task),
              taskId: task.id,
              judgeId: key,
              inputHash: task.inputHash,
              parserPolicy,
            });
            captured++;
          },
        });
        const left = await pendingCalibration(packet, store, key);
        console.log(
          `Kept ${captured} repl${captured === 1 ? "y" : "ies"} and ${replaced.length} replaced error record(s) privately in ${captureDir.split(path.sep).join("/")}/ (gitignored, never printed).`,
        );
        const after = await LedgerBudget.status(pool, evalConfig.budgetName);
        // Counts only: verdicts stay out of sight until the labels are committed.
        console.log(
          `judged ${result.judged}, unusable ${result.errors}, busy ${result.busy}; ` +
            `${gate.generationCalls} generation call(s) and ${gate.tokenCountCalls} token count(s) sent` +
            (result.stoppedBy ? `; stopped: ${result.stoppedBy}` : ""),
        );
        if (ledgerBefore && after)
          console.log(
            `Ledger ${evalConfig.budgetName}: counted $${(after.spentUsd - ledgerBefore.spentUsd).toFixed(6)}; $${after.remainingUsd.toFixed(6)} left.`,
          );
        status(left.length ? "incomplete" : "complete", {
          judged: result.judged,
          unusable: result.errors,
          busy: result.busy,
          pending: left.length,
          captured,
          preserved: replaced.length,
          calls: { generation: gate.generationCalls, tokenCount: gate.tokenCountCalls },
          stoppedBy: result.stoppedBy,
        });
        if (result.stoppedBy || result.errors || left.length) process.exitCode = 2;
      }
    } else {
      throw new Error(
        "Usage: npm run eval:label -- [prepare --run <id> | revise | restart | amend-parser | transition-judge | judge [--yes] | label | status]",
      );
    }
  } finally {
    await pool.end();
  }
}
