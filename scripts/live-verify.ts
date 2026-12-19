// The M3 live check: three real questions through the whole answer path, with the configured
// answer model (ANSWER_PROVIDER, ANSWER_MODEL) and the answer protocol it uses.
//   npm run verify:live -- --yes [--max-generation-calls N] [--no-new-embeddings]
// --no-new-embeddings uses cached query embeddings only: if any question's isn't cached, it stops
// before anything is called, and Voyage is never called.
// Every call reserves against the approved ledger budget (ANSWER_BUDGET_NAME) and a per-question
// cap. --max-generation-calls N caps the invocation's generation attempts at N, retries
// included, and its token counts at N too; a paid provider (Anthropic always, Gemini on the paid
// tier) needs it, and then the first 402 or 429 ends the run. Answer reservations are estimates with a margin, not guaranteed bounds: an overrun is
// recorded and stops all further calls (see SPEC §4.8).
// Each question has an expectation. Answerable ones must state the expected facts in sentences
// that cite a passage containing the supporting text; the out-of-corpus one must be refused
// because the model itself found no evidence. The process exits nonzero if any question errors or
// fails its expectation. It writes results/live/<timestamp>.json: outcomes, the checks, sources,
// timings, usage and list-price costs. No keys and no prompts; the raw model text is kept so the
// checks can be audited.
import { execFileSync } from "node:child_process";
import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import pg from "pg";
import { answerQuestion, type AnswerOutcome } from "../src/lib/answer/answer";
import { checkExpectation, type Expectation } from "../src/lib/answer/expectations";
import { LIVE_QUESTIONS as QUESTIONS } from "../src/lib/answer/live-questions";
import { readAppConfig } from "../src/lib/config";
import { LedgerBudget } from "../src/lib/cost/ledger";
import { PRICING_SOURCES, pricingCheckedOn, pricingFor } from "../src/lib/cost/pricing";
import { DispatchGate, stopStatusesFor } from "../src/lib/cost/dispatch-gate";
import { unverifiedLimits, withProviderQuota } from "../src/lib/cost/quota";
import { answerProtocolFor } from "../src/lib/answer/protocol";
import { cacheOnlyEmbedder, uncachedTexts } from "../src/lib/eval/embed-cache";
import { promptIdentity, protocolIdentity } from "../src/lib/eval/identity";
import type { Embedder } from "../src/lib/llm/embedder";
import { SpendGuard, stackBudgets } from "../src/lib/cost/spend-guard";
import { loadDotEnv } from "../src/lib/env";
import { createChatModel } from "../src/lib/llm/create-chat";
import { EMBEDDING_DIMS } from "../src/lib/llm/embedder";
import { createVoyageEmbedder } from "../src/lib/llm/voyage";

const describeExpectation = (e: Expectation) =>
  e.outcome === "refusal"
    ? { outcome: e.outcome, refusalReason: e.refusalReason }
    : {
        outcome: e.outcome,
        facts: e.facts.map((f) => ({
          name: f.name,
          topic: String(f.topic),
          require: f.require.map(String),
          forbid: f.forbid.map(String),
          support: String(f.support),
        })),
      };

// Voyage allows 3 requests a minute without a payment method; each question embeds one query.
const SPACING_MS = 25_000;
// Gemini's free tier runs on sheddable capacity (AI Studio status page): during a demand spike it
// answers 503 "high demand" until the spike passes. Retries wait 30 s, then 60 s, instead of the
// default 1 s and 2 s, which the first free-tier run showed are too short to outlast one.
const RETRY_BACKOFF_MS = (retry: number) => 30_000 * 2 ** retry;

const { values } = parseArgs({
  options: {
    yes: { type: "boolean", default: false },
    "max-generation-calls": { type: "string" },
    "no-new-embeddings": { type: "boolean", default: false },
  },
});
const noNewEmbeddings = values["no-new-embeddings"];
const ceilingSetting = values["max-generation-calls"];
const maxGenerationCalls = ceilingSetting === undefined ? undefined : Number(ceilingSetting);
if (
  maxGenerationCalls !== undefined &&
  (!Number.isInteger(maxGenerationCalls) || maxGenerationCalls < 1)
)
  throw new Error("--max-generation-calls must be a whole number, 1 or more");
loadDotEnv();
const config = readAppConfig();
// Before anything else: a model whose limits aren't recorded for the tier is never called.
const unverified =
  config.answerProvider === "gemini"
    ? unverifiedLimits(config.answerModel, config.geminiTier)
    : null;
if (unverified) throw new Error(`${unverified}. Nothing was called.`);
if (config.billing === "paid" && maxGenerationCalls === undefined) {
  throw new Error(
    `${config.answerProvider} bills every call: add --max-generation-calls N. Nothing was called.`,
  );
}
if (!values.yes) {
  throw new Error("This makes paid model calls. Run with --yes once a budget is approved.");
}

const pool = new pg.Pool({ connectionString: config.databaseUrl, max: 4 });
const ledger = new LedgerBudget(pool, config.budgetName);
const before = await LedgerBudget.status(pool, config.budgetName);
if (!before) throw new Error(`No approved budget "${config.budgetName}". Nothing was called.`);

const voyage = createVoyageEmbedder({
  apiKey: config.voyageApiKey,
  model: config.embedModel,
  dims: EMBEDDING_DIMS,
});
let embedder: Embedder = voyage;
if (noNewEmbeddings) {
  const missing = await uncachedTexts(
    pool,
    voyage,
    QUESTIONS.map((q) => q.question),
    "query",
  );
  if (missing.length) {
    await pool.end();
    const kinds = QUESTIONS.filter((q) => missing.includes(q.question)).map((q) => q.kind);
    throw new Error(
      `${missing.length} of ${QUESTIONS.length} query embeddings aren't cached (${kinds.join(", ")}), and --no-new-embeddings allows no Voyage call. Nothing was called.`,
    );
  }
  embedder = cacheOnlyEmbedder(pool, voyage);
}
// With a paid provider the first 402 or 429 ends the run: no retry, and no further question. The
// ceilings cover every attempt of the invocation, retries included.
const gate = new DispatchGate({
  stopOnStatus: stopStatusesFor(config.billing),
  ...(maxGenerationCalls !== undefined && {
    maxGenerationCalls,
    maxTokenCountCalls: maxGenerationCalls,
  }),
});
const chat = gate.wrap(
  withProviderQuota(createChatModel(config), config.answerProvider, pool, config.geminiTier),
);
const protocol = answerProtocolFor(chat);

const summarize = (o: AnswerOutcome) => ({
  outcome: o.kind,
  refusalReason: o.refusalReason,
  servedText: o.text,
  rawText: o.rawText,
  ...(o.structured && { structured: o.structured }),
  check: o.check,
  stopReason: o.stopReason,
  refusalCategory: o.refusalCategory,
  model: o.model,
  sources: o.sources.map((s) => ({ id: s.id, url: s.url, headingPath: s.headingPath })),
  timingsMs: o.timings,
  usage: o.usage,
  costUsdAtListPrice: o.costUsd,
  // Everything this question counted against its budgets, call by call (list prices).
  spend: o.spend,
});

const results: Record<string, unknown>[] = [];
const client = await pool.connect();
try {
  for (const [i, item] of QUESTIONS.entries()) {
    if (i > 0) await new Promise((resolve) => setTimeout(resolve, SPACING_MS));
    const budget = stackBudgets([new SpendGuard(config.requestCapUsd), ledger]);
    const base = {
      kind: item.kind,
      question: item.question,
      expectation: describeExpectation(item.expect),
    };
    try {
      const outcome = await answerQuestion(item.question, {
        client,
        embedder,
        embedPricing: pricingFor(config.embedModel),
        chat,
        priceOf: pricingFor,
        budget,
        corpus: "main",
        k: config.k,
        retrieval: { mode: config.retrievalMode },
        retryBackoffMs: RETRY_BACKOFF_MS,
      });
      const verification = checkExpectation(outcome, item.expect);
      results.push({ ...base, passed: verification.passed, verification, ...summarize(outcome) });
      const reason = outcome.refusalReason ? ` (${outcome.refusalReason})` : "";
      const problems = verification.problems.length ? ` · ${verification.problems.join("; ")}` : "";
      console.log(
        `${item.kind}: ${verification.passed ? "PASS" : "FAIL"} · ${outcome.kind}${reason} · ` +
          `$${outcome.costUsd.answer.toFixed(4)}${problems}`,
      );
    } catch (err) {
      const error = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
      results.push({ ...base, passed: false, outcome: "error", error });
      console.error(`${item.kind}: ERROR · ${error}`);
      // No further calls after a budget, quota or provider stop.
      if (
        err instanceof Error &&
        /Budget|SpendGuard|Quota|ProviderStop|DispatchRefused/.test(err.name)
      )
        break;
    }
  }
} finally {
  client.release();
}

const after = await LedgerBudget.status(pool, config.budgetName);
await pool.end();
const passed = results.filter((r) => r.passed === true).length;
const finishedAt = new Date().toISOString();
const git = (...args: string[]) => execFileSync("git", args, { encoding: "utf8" }).trim();
const file = path.join("results", "live", `${finishedAt.replace(/[:.]/g, "-")}.json`);
await mkdir(path.dirname(file), { recursive: true });
await writeFile(
  file,
  JSON.stringify(
    {
      kind: "live-verification",
      finishedAt,
      passed: passed === QUESTIONS.length,
      git: { commit: git("rev-parse", "HEAD"), dirty: git("status", "--porcelain") !== "" },
      settings: {
        ...chat.settings,
        k: config.k,
        retrievalMode: config.retrievalMode,
        requestCapUsd: config.requestCapUsd,
        answerProtocol: {
          id: protocol.id,
          prompt: promptIdentity(protocol),
          fingerprint: protocolIdentity(protocol),
        },
        queryEmbeddings: noNewEmbeddings ? "cached only" : "cache not used",
        retryBackoffMs: [RETRY_BACKOFF_MS(0), RETRY_BACKOFF_MS(1)],
        // Provenance: free and paid timings aren't comparable latency evidence.
        provider: config.answerProvider,
        providerTier: config.billing,
      },
      dispatch: {
        ceiling: maxGenerationCalls ?? null,
        generationCalls: gate.generationCalls,
        tokenCountCalls: gate.tokenCountCalls,
        stoppedBy: gate.stoppedBy,
      },
      budget: { name: config.budgetName, before, after },
      pricing: {
        checked: pricingCheckedOn(config.answerModel),
        sources: PRICING_SOURCES,
        note: "List price, not billed amounts.",
      },
      results,
    },
    null,
    2,
  ) + "\n",
);

const spent = (after?.spentUsd ?? 0) - before.spentUsd;
console.log(
  `Spent from "${config.budgetName}": $${spent.toFixed(4)} at list price; ` +
    `remaining $${(after?.remainingUsd ?? 0).toFixed(4)}.`,
);
console.log(`Result written to ${file}`);
console.log(`${passed}/${QUESTIONS.length} questions passed their expectations.`);
if (passed !== QUESTIONS.length) process.exitCode = 1;
