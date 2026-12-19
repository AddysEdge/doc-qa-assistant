// The evaluation harness (SPEC §5.5, M4-PLAN). Answers come from ANSWER_PROVIDER and
// verdicts from EVAL_JUDGE_PROVIDER, each with its own key. Every Gemini attempt is counted
// against the verified quota of the configured tier (GEMINI_TIER, free by default); Anthropic is
// always paid. The ledger tracks list-price estimates: m4-dev for the free tier only; a run with a
// paid provider needs its own approved row and --max-generation-calls.
//   npm run eval -- --subset dev                     preview only: what would run; no calls
//   npm run eval -- --subset dev --yes               Phase A: baseline answers and verdicts
//   npm run eval -- --subset smoke --runs 3 --no-judge --yes   noise answers before validation
//   npm run eval -- --subset smoke --runs 3 --yes    noise runs, judged once validation passed
//   npm run eval -- --subset smoke --config k-4 --yes                    an experiment arm
//   npm run eval -- --subset smoke --config <chosen> --repetition 4 --yes  one fresh, unused repetition (local M5 check)
//   npm run eval -- --subset dev --config fts-only --retrieval-only --yes  retrieval metrics only
//   npm run eval -- --subset test --config <chosen> --final --yes          once, after eval:select
// Run the same command on a later day to continue: finished items are skipped, failed ones
// retried. --stop-after-failures N (default 3; 0 = off) stops after N items in a row fail with
// timeouts, 429s or 5xx, so an overloaded free tier doesn't spend the day's quota on failures;
// rerun later. --max-items N answers at most N not-yet-answered items in this invocation (each
// with its retries and its verdict), then stops. --max-generation-calls N caps this invocation's
// generation attempts at N, answers and verdicts together, retries and verdicts of answers saved
// earlier included, and its token counts at N too; a paid run must set it. With a paid provider
// the first 402 or 429 ends the run without a retry; with the schema judge (v2-schema), so does a
// 400, the provider refusing the request or its schema. Every verdict reply is kept privately
// under notes/judge-diagnostics/ (gitignored), and the error records a retry may replace go first
// into a private history there. Once a validation round is drawn from Phase A's run, Phase A's
// verdicts must come from the judge that round is bound to (its packet, amendment and transitions).
// A results file is written once every item of every run is answered and judged. The
// last line is `EVAL_STATUS {...}`; the exit code is 0 when complete (or a preview), 2 when
// paused or incomplete, 1 on an error.
import { existsSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import pg from "pg";
import { answerProtocolFor } from "../src/lib/answer/protocol";
import { billingTierFor, paidBudgetProblem, readAppConfig } from "../src/lib/config";
import { LedgerBudget } from "../src/lib/cost/ledger";
import { pricingFor } from "../src/lib/cost/pricing";
import { stopStatusesFor, stopStatusesWithSchema } from "../src/lib/cost/dispatch-gate";
import {
  QuotaTracker,
  quotaGroupFor,
  unverifiedLimits,
  withProviderQuota,
  type QuotaGroup,
} from "../src/lib/cost/quota";
import { SpendGuard, stackBudgets } from "../src/lib/cost/spend-guard";
import { loadDotEnv } from "../src/lib/env";
import { lockProblems, type EvalItem } from "../src/lib/eval/dataset";
import { evalQueryEmbedder } from "../src/lib/eval/embed-cache";
import { readEvalConfig } from "../src/lib/eval/eval-config";
import { configFor } from "../src/lib/eval/experiments";
import { authorizeFinal, completeFinalAttempt } from "../src/lib/eval/final";
import {
  assertControlNotHeldOut,
  assertJudgingAllowed,
  assertTestRunAllowed,
  isPhaseA,
  type RunRequest,
} from "../src/lib/eval/guards";
import { loadDataset } from "../src/lib/eval/files";
import { corpusIdentity, identityHash, runIdentity } from "../src/lib/eval/identity";
import { runCallSummary } from "../src/lib/eval/call-summary";
import {
  judgeId,
  judgeIdentity,
  judgeInputFor,
  judgeInputHash,
  parserFor,
  parserPolicyIdentity,
  rubricFor,
  type Judge,
} from "../src/lib/eval/judge";
import {
  appendHistory,
  CAPTURE_ROOT,
  runCaptureDir,
  saveCapture,
} from "../src/lib/eval/judge-diagnostic";
import { createJudgeChat } from "../src/lib/eval/judge-model";
import { loadRounds, roundPaths, sealedItems } from "../src/lib/eval/label-files";
import { noise } from "../src/lib/eval/metrics";
import {
  EXIT_CODES,
  gitState,
  judgeQualificationNote,
  markdownSummary,
  runStatus,
  statusLine,
  writeResults,
  type EvalStatus,
} from "../src/lib/eval/report";
import { repetitionsFor } from "../src/lib/eval/repetitions";
import { pendingWork, runEval, runRetrieval, scoreRun } from "../src/lib/eval/runner";
import { RESULTS_SCHEMA } from "../src/lib/eval/selection";
import { EvalStore } from "../src/lib/eval/store";
import { roundBinding } from "../src/lib/eval/validation";
import { qualifiedJudge, evaluationBasis } from "../src/lib/eval/qualification";
import { createChatModel } from "../src/lib/llm/create-chat";
import { EMBEDDING_DIMS } from "../src/lib/llm/embedder";
import { VOYAGE_REDUCED_PACING } from "../src/lib/llm/paced-embedder";
import { createVoyageEmbedder } from "../src/lib/llm/voyage";

const finish = (status: EvalStatus, details: Record<string, unknown> = {}) => {
  console.log(statusLine(status, details));
  process.exitCode = EXIT_CODES[status];
};

try {
  finish(...(await evaluate()));
} catch (err) {
  console.error(err instanceof Error ? err.message : String(err));
  finish("failed", { error: err instanceof Error ? err.name : "Error" });
}

async function evaluate(): Promise<[EvalStatus, Record<string, unknown>]> {
  const { values } = parseArgs({
    options: {
      subset: { type: "string" },
      config: { type: "string", default: "baseline" },
      runs: { type: "string", default: "1" },
      repetition: { type: "string" },
      "retrieval-only": { type: "boolean", default: false },
      "no-judge": { type: "boolean", default: false },
      final: { type: "boolean", default: false },
      "rerun-reason": { type: "string" },
      "stop-after-failures": { type: "string", default: "3" },
      "max-items": { type: "string" },
      "max-generation-calls": { type: "string" },
      yes: { type: "boolean", default: false },
    },
  });
  const ceilingSetting = values["max-generation-calls"];
  const maxGenerationCalls = ceilingSetting === undefined ? undefined : Number(ceilingSetting);
  if (
    maxGenerationCalls !== undefined &&
    (!Number.isInteger(maxGenerationCalls) || maxGenerationCalls < 1)
  )
    throw new Error("--max-generation-calls must be a whole number, 1 or more");
  const maxItems = values["max-items"] === undefined ? undefined : Number(values["max-items"]);
  if (maxItems !== undefined && (!Number.isInteger(maxItems) || maxItems < 1))
    throw new Error("--max-items must be a whole number of items, 1 or more");
  const overloadStopAfter = Number(values["stop-after-failures"]);
  if (!Number.isInteger(overloadStopAfter) || overloadStopAfter < 0)
    throw new Error("--stop-after-failures must be 0 (off) or a whole number of items");
  loadDotEnv();
  const app = readAppConfig();
  const evalConfig = readEvalConfig();
  const config = configFor(values.config);
  const retrievalOnly = values["retrieval-only"];
  if (config.retrievalOnly && !retrievalOnly) {
    throw new Error(`${config.name} is measured on retrieval only: add --retrieval-only.`);
  }
  const repetitions = repetitionsFor({
    runs: values.runs,
    repetition: values.repetition,
    final: values.final,
  });

  // ---- The frozen dataset and the subset ----------------------------------------------------
  const { items, fixtures, lock: maybeLock } = await loadDataset();
  if (!maybeLock)
    throw new Error("The dataset isn't frozen yet: review it, then npm run eval:freeze.");
  const lock = maybeLock;
  const drift = lockProblems(items, lock);
  if (drift.length) throw new Error(`The dataset no longer matches its lock: ${drift[0]!.message}`);
  const smoke = new Set(lock.smoke);
  const subsets: Record<string, (i: EvalItem) => boolean> = {
    smoke: (i) => smoke.has(i.id),
    dev: (i) => i.split === "dev",
    test: (i) => i.split === "test",
    full: () => true,
  };
  const inSubset = subsets[values.subset ?? ""];
  if (!inSubset) throw new Error("--subset must be smoke, dev, test or full");
  const chosen = items.filter(inSubset);
  // Test results are for the final config only, chosen on dev; they never feed back into tuning.
  const request: RunRequest = {
    subset: values.subset!,
    includesTest: chosen.some((i) => i.split === "test"),
    final: values.final,
    config: config.name,
    repetitions,
    judging: !values["no-judge"] && !retrievalOnly,
    devOnly: chosen.every((i) => i.split === "dev"),
  };
  assertTestRunAllowed(request);
  // Whether each provider bills its calls: Anthropic always, Gemini per GEMINI_TIER.
  const answerBilling = app.billing;
  const judgeBilling = request.judging
    ? billingTierFor(evalConfig.judgeProvider, app.geminiTier)
    : null;
  const paid = answerBilling === "paid" || judgeBilling === "paid";

  const pool = new pg.Pool({ connectionString: app.databaseUrl, max: 4 });
  try {
    return await main(pool);
  } finally {
    await pool.end();
  }

  async function main(pool: pg.Pool): Promise<[EvalStatus, Record<string, unknown>]> {
    // A missing or stopped ledger row refuses --yes; the preview explains it and goes on.
    const ledger = await LedgerBudget.status(pool, evalConfig.budgetName);
    const ledgerProblem = !ledger
      ? `no "${evalConfig.budgetName}" ledger row (npm run budget -- create --name ${evalConfig.budgetName} --cap-usd <the approved amount>)`
      : ledger.stoppedReason
        ? `"${evalConfig.budgetName}" is stopped: ${ledger.stoppedReason}`
        : null;
    if (ledgerProblem && values.yes) throw new Error(`${ledgerProblem}. Nothing was sent.`);
    if (ledger) {
      console.log(
        `Ledger ${evalConfig.budgetName}: $${ledger.remainingUsd.toFixed(4)} of $${ledger.capUsd} left ` +
          (paid
            ? "(list-price estimates of paid calls; the bill is in the provider's console, not here)."
            : "(list-price tracking; no paid usage)."),
      );
    }

    const voyage = createVoyageEmbedder({
      apiKey: app.voyageApiKey,
      model: app.embedModel,
      dims: EMBEDDING_DIMS,
    });
    // Paced to Voyage's reduced limits (no payment method on the account); cache hits don't wait.
    const embedder = evalQueryEmbedder(pool, voyage, VOYAGE_REDUCED_PACING);
    const budgetFor = () =>
      stackBudgets([
        new SpendGuard(evalConfig.requestCapUsd),
        new LedgerBudget(pool, evalConfig.budgetName),
      ]);
    const reviewed = `${items.filter((i) => i.reviewed).length}/${items.length}`;

    if (retrievalOnly) {
      const answerable = chosen.filter((i) =>
        ["single_fact", "synthesis", "procedural"].includes(i.type),
      );
      console.log(
        `${config.name} on ${values.subset}: ${answerable.length} answerable items; Voyage query embeddings are cached; no answer or judge call.`,
      );
      if (ledgerProblem) console.log(`Can't run yet: ${ledgerProblem}.`);
      if (!values.yes) return ["preview", {}];
      const result = await runRetrieval(
        { items: chosen, config },
        { pool, embedder, embedPricing: pricingFor(app.embedModel), budgetFor },
      );
      const base = await writeResults(
        `retrieval-${config.name}-${values.subset}`,
        {
          schema: RESULTS_SCHEMA,
          kind: "retrieval",
          status: "complete",
          subset: values.subset,
          config,
          means: result.means,
          items: result.scores,
          git: gitState(),
          dataset: lock.datasetHash,
          reviewed,
        },
        [
          `# Retrieval: ${config.name} on ${values.subset}`,
          "",
          `recall@${config.k} ${result.means.recallAtK?.toFixed(3)} · hit@${config.k} ${result.means.hitAtK?.toFixed(3)} · MRR ${result.means.mrr?.toFixed(3)}`,
          "",
        ].join("\n"),
        new Set(),
      );
      console.log(`Wrote ${base}.json (${embedder.hits()} cached query embeddings reused).`);
      return ["complete", { results: `${base}.json` }];
    }

    // ---- Answer and judge models: each on its own provider, with that provider's own key -----
    const geminiTier = app.geminiTier;
    const budgetProblem = paidBudgetProblem(evalConfig.budgetName, paid ? "paid" : "free");
    const chat = withProviderQuota(createChatModel(app), app.answerProvider, pool, geminiTier);
    assertControlNotHeldOut(request, answerProtocolFor(chat).id);
    const judge: Judge | null = request.judging
      ? {
          chat: createJudgeChat(evalConfig, { geminiTier, timeoutMs: app.timeoutMs, pool }),
          rubric: rubricFor(evalConfig.rubric),
          parser: parserFor(rubricFor(evalConfig.rubric)),
        }
      : null;
    // Gemini counts against its tier's recorded quota. Anthropic's limits are the account's own
    // (Console), not enforced here: a 429 ends the run instead.
    const quotaGroups: [string, QuotaGroup][] = [];
    if (app.answerProvider === "gemini")
      quotaGroups.push(["answers", quotaGroupFor(app.answerModel, geminiTier)]);
    if (judge && evalConfig.judgeProvider === "gemini")
      quotaGroups.push(["judge", quotaGroupFor(evalConfig.judgeModel, geminiTier)]);
    const models = [app.answerModel, ...(judge ? [evalConfig.judgeModel] : [])];
    const priceProblem = (model: string) => {
      try {
        pricingFor(model);
        return null;
      } catch (err) {
        return err instanceof Error ? err.message : String(err);
      }
    };
    // What would refuse --yes. The preview explains each one and sends nothing either way.
    const blockers = [
      ledgerProblem,
      budgetProblem && `EVAL_BUDGET_NAME: ${budgetProblem}`,
      ...quotaGroups.map(([, group]) =>
        group.limits ? null : unverifiedLimits(group.name.replace(/@paid$/, ""), geminiTier),
      ),
      ...models.map(priceProblem),
      paid && maxGenerationCalls === undefined
        ? "a run with a paid provider needs --max-generation-calls N, its ceiling on generation calls"
        : null,
    ].filter((b): b is string => !!b);
    const stopOnStatus = (judge?.rubric.protocol ? stopStatusesWithSchema : stopStatusesFor)(
      paid ? "paid" : "free",
    );
    const judgeKey = judge ? judgeId(judge) : null;
    const validated = await qualifiedJudge();
    if ("basis" in validated)
      console.log(
        "Evaluation basis: AI-reviewed portfolio release; independent human validation incomplete.",
      );
    assertJudgingAllowed({
      ...request,
      judgeId: judgeKey,
      ...(judge?.parser && {
        parserPolicy: judge.parser.id,
        parserFingerprint: parserPolicyIdentity(judge.parser),
      }),
      validated,
    });

    const store = new EvalStore(pool);
    const client = await pool.connect();
    const corpus = await corpusIdentity(client, config.corpus).finally(() => client.release());
    const identityOf = (repetition: number) =>
      runIdentity({
        lock,
        fixtures,
        corpus,
        queryEmbedder: { model: embedder.model, dims: embedder.dims },
        config,
        answerModel: chat,
        repetition,
      });

    // ---- The final evaluation: bound to the verified selection, one attempt at a time ------
    let final: Awaited<ReturnType<typeof authorizeFinal>> | null = null;
    if (request.final) {
      final = await authorizeFinal({
        pool,
        lock,
        validated,
        identity: identityOf(1),
        judgeId: judgeKey,
        rerunReason: values["rerun-reason"],
        dryRun: !values.yes,
      });
      console.log(
        `Final evaluation: ${final.action === "resume" ? "resuming" : final.action === "rerun" ? "a justified new" : "the first"} attempt ${final.attempt} on the holdout.`,
      );
    }
    const runIdOf = (repetition: number) =>
      final ? final.runId : identityHash(identityOf(repetition));

    // ---- Phase A's verdicts are a validation round's evidence -------------------------------
    // Once a round is drawn from this run, and until its agreement fixes it, its verdicts must
    // come from the judge the round is bound to now, read under the same policy.
    if (judge && isPhaseA(request)) {
      const round = (await loadRounds()).filter((r) => r.packet.runId === runIdOf(1)).at(-1);
      if (round && !existsSync(roundPaths(round.round).agreement)) {
        const binding = await roundBinding(round.round);
        if (binding.problems.length)
          throw new Error(
            `Round ${round.round}'s judge binding isn't usable: ${binding.problems.join("; ")}. Nothing was sent.`,
          );
        const policy = { id: judge.parser!.id, fingerprint: parserPolicyIdentity(judge.parser!) };
        if (
          binding.judgeId !== judgeKey ||
          binding.parserPolicy.id !== policy.id ||
          binding.parserPolicy.fingerprint !== policy.fingerprint
        )
          throw new Error(
            `Phase A's verdicts are round ${round.round}'s evidence, bound to judge ${binding.judgeId.slice(0, 8)}… ` +
              `(rubric ${binding.rubric}, ${binding.parserPolicy.id}); the configured judge is ${judgeKey!.slice(0, 8)}… ` +
              `(rubric ${judge.rubric.version}, ${policy.id}). Nothing was sent.`,
          );
        console.log(
          `Round ${round.round}'s binding: judge ${binding.judgeId.slice(0, 8)}… (rubric ${binding.rubric}, ` +
            `${binding.parserPolicy.id} ${binding.parserPolicy.fingerprint.slice(0, 8)}…), packet ` +
            `${binding.packetSha256?.slice(0, 8)}…, ${binding.transitions.length} judge transition(s); matches the configured judge.`,
        );
      }
    }

    // ---- Preview: what's left, and today's quota -------------------------------------------
    let answersLeft = 0;
    let verdictsLeft = 0;
    for (const repetition of repetitions) {
      const pending = await pendingWork(
        store,
        runIdOf(repetition),
        chosen,
        judgeKey,
        judge?.rubric.context,
      );
      answersLeft += pending.answers;
      verdictsLeft += pending.verdicts;
      // Which run a resume continues: a changed identity would show a new id and fresh counts.
      console.log(
        `run ${repetition}: ${runIdOf(repetition)} (${pending.answers} answer(s) and up to ${pending.verdicts} verdict(s) left)`,
      );
    }
    for (const [label, group] of quotaGroups) {
      const usage = await new QuotaTracker(pool, group).usage();
      console.log(
        `${label}: ${group.name} (${geminiTier} tier), ${usage.used} of ${group.limits?.perDay ?? "UNVERIFIED"} requests used today (${usage.date} Pacific).`,
      );
    }
    const roles: [string, string, string][] = [
      ["answers", app.answerProvider, app.answerModel],
      ...(judge
        ? [["judge", evalConfig.judgeProvider, evalConfig.judgeModel] as [string, string, string]]
        : []),
    ];
    for (const [label, provider, model] of roles) {
      if (provider !== "anthropic") continue;
      console.log(
        `${label}: ${model} (Anthropic, paid). No quota is counted here; the account's rate limits apply, and a 429 ends the run.`,
      );
    }
    const listPrice = (model: string) => {
      if (priceProblem(model)) return `${model} (no recorded price)`;
      const p = pricingFor(model);
      return `${model} $${p.inputPerMTok} / $${p.outputPerMTok} per MTok`;
    };
    console.log(
      `${config.name} on ${values.subset} × ${repetitions.length} run(s): up to ${answersLeft} answer call(s) and ` +
        `${judge ? `up to ${verdictsLeft}` : "no"} judge call(s) left, plus retries. List prices: answers ` +
        `${listPrice(app.answerModel)}${judge ? `; judge ${listPrice(evalConfig.judgeModel)}` : ""}. ` +
        (paid
          ? "Paid calls: the provider bills its own token counts; the ledger's reservations are estimates, not a billing guarantee."
          : "The free tier bills nothing; that isn't verified."),
    );
    console.log(
      "Controls: " +
        [
          maxItems !== undefined ? `at most ${maxItems} new item(s)` : "no item limit",
          maxGenerationCalls !== undefined
            ? `at most ${maxGenerationCalls} generation call(s) (answers and verdicts, retries ` +
              `included) and ${maxGenerationCalls} token count(s)`
            : "no generation-call ceiling",
          stopOnStatus.length
            ? `the first ${stopOnStatus.join(" or ")} ends the run, without a retry`
            : "429s and 5xx are retried (free tier)",
          ...(judge
            ? [
                `judge replies are read under ${judge.parser!.id} (${parserPolicyIdentity(judge.parser!).slice(0, 8)}…)` +
                  (judge.rubric.protocol
                    ? ", with each input's response schema sent on its token count and generation"
                    : ""),
              ]
            : []),
        ].join("; ") +
        ".",
    );
    for (const blocker of blockers) console.log(`Can't run yet: ${blocker}.`);
    if (!values.yes) {
      console.log("Preview only: nothing was sent. Add --yes to run.");
      return ["preview", { answersLeft, verdictsLeft, blockers }];
    }
    if (blockers.length) throw new Error(`${blockers.join("; ")}. Nothing was sent.`);

    // ---- Private capture: every verdict reply, and the error records a retry may replace -----
    // Under notes/ (gitignored); only the folder's path and counts are printed.
    const stamp = new Date().toISOString().replace(/[:.]/g, "-");
    const captureDir = path.join(CAPTURE_ROOT, `${stamp}-${config.name}-${values.subset}`);
    let captured = 0;
    let preserved = 0;
    if (judge) {
      const replaced: object[] = [];
      for (const repetition of repetitions) {
        const runId = runIdOf(repetition);
        const answers = await store.answers(runId);
        for (const item of chosen) {
          const a = answers.get(item.id);
          if (a?.status !== "done" || a.outcome?.kind !== "answer") continue;
          const inputHash = judgeInputHash(judgeInputFor(item, a.outcome, judge.rubric));
          const existing = await store.judgmentFor(runId, item.id, judgeKey!, inputHash);
          if (existing?.status === "error")
            replaced.push({
              preservedAt: new Date().toISOString(),
              runId,
              itemId: item.id,
              judgeId: judgeKey,
              inputHash,
              record: existing,
            });
        }
      }
      if (replaced.length) await appendHistory(captureDir, replaced);
      preserved = replaced.length;
    }
    const replyPolicy = judge?.parser && {
      id: judge.parser.id,
      fingerprint: parserPolicyIdentity(judge.parser),
    };

    // ---- Run, then score ---------------------------------------------------------------------
    const { runs, stoppedBy, calls } = await runEval(
      { items: chosen, fixtures, lock, config, repetitions, ...(final && { final: final.final }) },
      {
        pool,
        store,
        embedder,
        embedPricing: pricingFor(app.embedModel),
        chat,
        judge,
        priceOf: pricingFor,
        budgetFor,
        overloadStopAfter,
        ...(maxItems !== undefined && { maxAnswerItems: maxItems }),
        ...(maxGenerationCalls !== undefined && {
          maxGenerationCalls,
          maxTokenCountCalls: maxGenerationCalls,
        }),
        stopOnStatus,
        providerTier: answerBilling,
        ...(judgeBilling && { judgeProviderTier: judgeBilling }),
        answerProvider: app.answerProvider,
        ...(judge && { judgeProvider: evalConfig.judgeProvider }),
        ...(judge && {
          captureJudgeReply: async (runId, item, inputHash, reply) => {
            await saveCapture(runCaptureDir(captureDir, runId), {
              ...reply,
              capturedAt: new Date().toISOString(),
              runId,
              itemId: item.id,
              judgeId: judgeKey!,
              inputHash,
              ...(replyPolicy && { parserPolicy: replyPolicy }),
            });
            captured++;
          },
        }),
        log: console.log,
      },
    );
    if (stoppedBy) console.log(`Stopped: ${stoppedBy}`);
    if (judge)
      console.log(
        `Kept ${captured} judge repl${captured === 1 ? "y" : "ies"} and ${preserved} replaced error record(s) privately` +
          (captured || preserved
            ? ` in ${captureDir.split(path.sep).join("/")}/ (gitignored, never printed).`
            : "."),
      );
    console.log(
      `Sent ${calls.generation} generation call(s) and ${calls.tokenCount} token count(s)` +
        (maxGenerationCalls !== undefined ? ` (ceiling ${maxGenerationCalls} each).` : "."),
    );
    const scored = await Promise.all(
      runs.map(async (r) => ({
        ...r,
        ...(await scoreRun(store, r.runId, chosen, judgeKey, judge?.rubric.context)),
      })),
    );
    const complete =
      scored.length === repetitions.length &&
      scored.every((r) => r.aggregates.missing === 0 && (!judge || r.aggregates.unjudged === 0));
    const summaries = new Map<string, Awaited<ReturnType<typeof runCallSummary>>>();
    for (const r of scored) {
      const s = await runCallSummary(store, r.runId, judgeKey);
      summaries.set(r.runId, s);
      console.log(
        `run ${r.repetition} (${r.runId.slice(0, 12)}): ${r.aggregates.missing} missing, ${r.aggregates.unjudged} unjudged, ${r.busy} busy elsewhere.`,
      );
      console.log(
        `  answers ${s.answers.answered} answered, ${s.answers.refused} refused, ${s.answers.errors} errored; ` +
          `verdicts ${s.verdicts.done} done, ${s.verdicts.errors} errored. List price $${(s.answers.listPriceUsd + s.verdicts.listPriceUsd).toFixed(6)} ` +
          `(answers $${s.answers.listPriceUsd.toFixed(6)}, verdicts $${s.verdicts.listPriceUsd.toFixed(6)}, query embeddings $${s.answers.queryEmbeddingListPriceUsd.toFixed(7)}); ` +
          `the guard counted $${(s.answers.guardCountedUsd + s.verdicts.guardCountedUsd).toFixed(6)}.`,
      );
      // Calibration verdicts share the run, so they're counted apart: counts and sums only.
      console.log(
        `  calibration verdicts (eval:label, counted apart): ${s.calibrationVerdicts.done} done, ${s.calibrationVerdicts.errors} errored; ` +
          `list price $${s.calibrationVerdicts.listPriceUsd.toFixed(6)}, the guard counted $${s.calibrationVerdicts.guardCountedUsd.toFixed(6)}.`,
      );
    }
    const progress = scored.map((r) => ({
      runId: r.runId,
      missing: r.aggregates.missing,
      unjudged: r.aggregates.unjudged,
    }));
    if (!complete) {
      console.log(
        "Not complete yet: run the same command again (after the quota resets if it ran out).",
      );
      return [runStatus(stoppedBy, false), { stoppedBy, calls, runs: progress }];
    }
    const spread = scored.length > 1 ? noise(scored.map((r) => r.aggregates)) : null;
    const notes = [
      `Dataset ${lock.datasetHash.slice(0, 12)}, reviewed ${reviewed}. Config ${config.name}.`,
      `Answer model ${app.answerModel} (${app.answerProvider}); judge ${judge ? `${evalConfig.judgeModel} (${evalConfig.judgeProvider}), rubric ${judge.rubric.version}, ${judgeQualificationNote(validated, judgeKey!)}` : "none (answers only)"}.`,
      "Per-item verdicts of blind-label candidates are withheld until a round's labels for them are committed and the round hasn't failed or been replaced.",
      ...(judge
        ? [
            `Judge replies read under ${judge.parser!.id}. Verdict calls and costs cover this run's own items; calibration verdicts stored under the run are summarized apart (calibrationVerdicts).`,
          ]
        : []),
      `Provider tier(s): ${[...new Set(scored.map((r) => r.aggregates.latencyTier))].join(", ")}. ` +
        "A run whose answers came from both the free and the paid tier reports no latency: the timings aren't comparable.",
      paid
        ? "Costs are list prices from provider-reported tokens, not the bill; the guard's reservations are estimates, not a billing guarantee."
        : "Costs are list-price estimates. The free tier bills nothing, but that isn't verified from a bill.",
    ];
    if ("basis" in validated)
      notes.push(
        "Evaluation basis: AI-reviewed portfolio release; independent human validation incomplete.",
      );
    const base = await writeResults(
      final ? `final-${config.name}-attempt-${final.attempt}` : `${config.name}-${values.subset}`,
      {
        schema: RESULTS_SCHEMA,
        kind: "eval",
        status: "complete",
        subset: values.subset,
        includesTest: request.includesTest,
        config,
        git: gitState(),
        dataset: lock.datasetHash,
        reviewed,
        judge: judge ? judgeIdentity(judge) : null,
        judgeId: judgeKey,
        ...("basis" in validated && { qualification: evaluationBasis(validated) }),
        judgeParser: judge?.parser
          ? { id: judge.parser.id, fingerprint: parserPolicyIdentity(judge.parser) }
          : null,
        ...(final && { final: final.final }),
        runs: scored.map((r) => ({
          runId: r.runId,
          repetition: r.repetition,
          identity: r.identity,
          aggregates: r.aggregates,
          // Aggregate calls, tokens, timings and costs; per-item verdicts stay sealed below.
          calls: summaries.get(r.runId),
          items: r.scores,
        })),
        spread,
      },
      markdownSummary(
        `${config.name} on ${values.subset}`,
        scored.map((r) => ({ label: `run ${r.repetition}`, aggregates: r.aggregates })),
        spread,
        notes,
      ),
      await sealedItems(items),
    );
    if (final) await completeFinalAttempt(pool, final.final.holdout, final.attempt, `${base}.json`);
    console.log(`Wrote ${base}.json and .md`);
    return ["complete", { results: `${base}.json`, runs: progress }];
  }
}
