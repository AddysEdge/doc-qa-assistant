// Chunks and embeds the pinned corpus into Postgres.
// Without --yes it's a dry run: it prints what would be embedded and the estimated cost.
// A real run needs an explicit cap and the approved ledger row it spends from
// (--yes --max-usd 0.20 --budget embeddings): every batch must fit both, and is recorded
// against the row. It writes a result file to results/ingest/, with counts and costs only, never
// keys or raw API responses.
// --corpus and --max-chunk-tokens build a second corpus for the M4 chunk-size experiment, e.g.
//   npm run ingest -- --corpus main-400 --max-chunk-tokens 400 --reduced-rate-limits --yes --max-usd 0.20 --budget embeddings
import { execFileSync } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { parseArgs } from "node:util";
import pg from "pg";
import { LedgerBudget } from "../src/lib/cost/ledger";
import { PRICING_CHECKED, PRICING_SOURCES, pricingFor } from "../src/lib/cost/pricing";
import { SpendGuard } from "../src/lib/cost/spend-guard";
import { loadDotEnv, requireEnv } from "../src/lib/env";
import { DEFAULT_CHUNK_OPTIONS } from "../src/lib/ingest/chunk";
import { contentHash, type Manifest } from "../src/lib/ingest/fetch";
import { ingestPages } from "../src/lib/ingest/ingest";
import { ingestionBudget } from "../src/lib/ingest/run-budget";
import { EMBEDDING_DIMS } from "../src/lib/llm/embedder";
import { createVoyageEmbedder } from "../src/lib/llm/voyage";

const { values } = parseArgs({
  options: {
    yes: { type: "boolean", default: false },
    "max-usd": { type: "string" },
    // The approved ledger row this run spends from, e.g. embeddings. Required with --yes.
    budget: { type: "string" },
    corpus: { type: "string", default: "main" },
    "max-chunk-tokens": { type: "string" },
    // Voyage accounts without a payment method are limited to 3 requests and 10K tokens per
    // minute. This sends one request every 61 s, each with at most 5,000 estimated tokens and
    // 25,000 characters, and waits 65 s before retrying a 429. The first version (7,000 tokens,
    // no character cap) got a persistent 429 on a 35,719-character batch whose token estimate was
    // normal. Voyage doesn't document how it counts toward the limit, so batches are now capped
    // on both measures.
    "reduced-rate-limits": { type: "boolean", default: false },
  },
});
const chunkOptions = {
  ...DEFAULT_CHUNK_OPTIONS,
  ...(values["max-chunk-tokens"] && { maxTokens: Number(values["max-chunk-tokens"]) }),
};
if (!Number.isInteger(chunkOptions.maxTokens) || chunkOptions.maxTokens < 100) {
  throw new Error("--max-chunk-tokens must be a whole number of at least 100");
}
if (!/^[a-z0-9-]+$/.test(values.corpus))
  throw new Error("--corpus must be lowercase letters, digits or dashes");
const pacing = values["reduced-rate-limits"]
  ? {
      maxBatchEstimatedTokens: 5_000,
      maxBatchChars: 25_000,
      minIntervalMs: 61_000,
      retryBackoffMs: () => 65_000,
    }
  : {};
if (values.yes && values["max-usd"] === undefined) {
  throw new Error("A real run needs an explicit cap, e.g. --yes --max-usd 0.50");
}
if (values.yes && values.budget === undefined) {
  throw new Error(
    "A real run needs the approved ledger row it spends from, e.g. --budget m4-ai-embeddings",
  );
}
loadDotEnv();

const manifest = JSON.parse(await readFile("corpus/manifest.json", "utf8")) as Manifest;
const pages = [];
for (const { page, sha256 } of manifest.pages) {
  const file = path.join("data", "raw", manifest.version, page);
  const html = await readFile(file, "utf8").catch(() => {
    throw new Error(`${page} is missing. Run: npm run corpus:fetch`);
  });
  if (contentHash(html) !== sha256) {
    throw new Error(`${page} doesn't match the manifest. Run: npm run corpus:fetch`);
  }
  pages.push({ page, html });
}

const model = requireEnv("EMBED_MODEL");
const pricing = pricingFor(model);
const maxUsd = Number(values["max-usd"] ?? "0");
const embedder = createVoyageEmbedder({
  apiKey: values.yes ? requireEnv("VOYAGE_API_KEY") : "",
  model,
  dims: EMBEDDING_DIMS,
});

const startedAt = new Date();
const databaseUrl = requireEnv("DATABASE_URL");
// The ledger row is checked on a dry run too, so a preview shows what a real run could spend.
const ledgerPool = values.budget ? new pg.Pool({ connectionString: databaseUrl, max: 2 }) : null;
const spending = ledgerPool ? await ingestionBudget(ledgerPool, values.budget!, maxUsd) : null;
const guard = spending?.guard ?? new SpendGuard(maxUsd);
if (spending) {
  const b = spending.before;
  console.log(
    `Ledger ${b.name}: $${b.remainingUsd.toFixed(6)} of $${b.capUsd} left ` +
      `($${b.spentUsd.toFixed(6)} spent, $${b.reservedUsd.toFixed(6)} reserved).`,
  );
}
const client = new pg.Client({ connectionString: databaseUrl });
await client.connect();
let report;
try {
  report = await ingestPages({
    client,
    corpus: values.corpus,
    baseUrl: manifest.baseUrl,
    chunkOptions,
    pages,
    embedder,
    pricing,
    guard: spending?.budget ?? guard,
    dryRun: !values.yes,
    // Batches are sized by the guaranteed upper bound, so none can pass Voyage's 320K-token
    // per-request limit.
    maxBatchTokens: 300_000,
    ...pacing,
    log: console.log,
  });
} finally {
  await client.end();
}
const ledgerAfter =
  ledgerPool && values.budget ? await LedgerBudget.status(ledgerPool, values.budget) : null;
await ledgerPool?.end();

const usd = (n: number) => `$${n.toFixed(4)}`;
console.log(
  `Pages: ${report.pages} | chunks: ${report.chunks} | reused: ${report.reused} | ` +
    `to embed: ${report.toEmbed}`,
);
console.log(
  `Estimated: ${report.estimatedTokens.toLocaleString()} tokens ≈ ${usd(report.estimatedUsd)} ` +
    `(${model} list price $${pricing.inputPerMTok}/MTok). Reservation bound: ` +
    `${report.tokenUpperBound.toLocaleString()} tokens.`,
);
if (!values.yes) {
  console.log("Dry run: nothing was sent. Rerun with --yes --max-usd <cap> to embed.");
  process.exit(0);
}

// Compare like with like: the estimate for the batches that finished against what the provider
// reported for them. On a stopped run, the whole-plan estimate covers chunks never sent.
const estimatedCompleted = report.batches.reduce((sum, b) => sum + b.estimatedTokens, 0);
const errorPct =
  report.actualTokens > 0
    ? ((estimatedCompleted - report.actualTokens) / report.actualTokens) * 100
    : null;
const git = (...args: string[]) => execFileSync("git", args, { encoding: "utf8" }).trim();
const result = {
  kind: "ingest",
  status: report.stopped ? "stopped" : "completed",
  stoppedReason: report.stopped ?? null,
  startedAt: startedAt.toISOString(),
  finishedAt: new Date().toISOString(),
  git: { commit: git("rev-parse", "HEAD"), dirty: git("status", "--porcelain") !== "" },
  corpus: {
    name: values.corpus,
    docsVersion: manifest.version,
    manifestFetchedAt: manifest.fetchedAt,
    pages: report.pages,
  },
  chunking: { ...chunkOptions, tokenizer: "o200k_base (gpt-tokenizer)" },
  embedding: { model, dims: EMBEDDING_DIMS, inputType: "document" },
  pacing: {
    reducedRateLimits: values["reduced-rate-limits"],
    maxBatchEstimatedTokens: pacing.maxBatchEstimatedTokens ?? null,
    maxBatchChars: pacing.maxBatchChars ?? null,
    minIntervalMs: pacing.minIntervalMs ?? null,
  },
  chunks: { total: report.chunks, reused: report.reused, toEmbed: report.toEmbed },
  tokens: {
    // Local o200k estimate for every chunk this run planned to embed.
    estimatedLocalO200k: report.estimatedTokens,
    // The same estimate, for the batches that finished, and what the provider reported for them.
    estimatedCompletedBatches: estimatedCompleted,
    providerReported: report.actualTokens,
    // (estimated - provider) / provider over completed batches. Positive: the estimate was high.
    estimateErrorPctCompletedBatches: errorPct === null ? null : Number(errorPct.toFixed(2)),
    reservedUpperBound: report.tokenUpperBound,
    upperBoundMethod:
      "UTF-8 bytes after NFC, plus the longest input_type prompt and 8 tokens per text " +
      "(voyage-4 uses a byte-level BPE tokenizer)",
  },
  costUsdAtListPrice: {
    pricePerMTok: pricing.inputPerMTok,
    estimated: report.estimatedUsd,
    providerReported: report.actualUsd,
    cap: guard.capUsd,
    spentPerGuard: guard.spentUsd,
    pricingChecked: PRICING_CHECKED,
    pricingSources: PRICING_SOURCES,
    note: "List price. Voyage free-tier tokens can make the billed amount lower.",
  },
  // The approved row this run was counted against, before and after. Failed attempts count at
  // their reservation, as everywhere in the ledger.
  ledger: spending
    ? {
        budget: spending.before.name,
        capUsd: spending.before.capUsd,
        spentUsdBefore: spending.before.spentUsd,
        spentUsdAfter: ledgerAfter?.spentUsd ?? null,
        reservedUsdAfter: ledgerAfter?.reservedUsd ?? null,
        remainingUsdAfter: ledgerAfter?.remainingUsd ?? null,
        stoppedReasonAfter: ledgerAfter?.stoppedReason ?? null,
      }
    : null,
  batches: report.batches,
};
const outDir = path.join("results", "ingest");
await mkdir(outDir, { recursive: true });
const outFile = path.join(outDir, `${result.finishedAt.replace(/[:.]/g, "-")}.json`);
await writeFile(outFile, JSON.stringify(result, null, 2) + "\n");

console.log(
  `Provider-reported: ${report.actualTokens.toLocaleString()} tokens ≈ ${usd(report.actualUsd)}` +
    (errorPct === null ? "" : `. Estimate error over completed batches: ${errorPct.toFixed(2)}%.`),
);
console.log(`Result written to ${outFile}`);
if (report.stopped) {
  console.error(`Stopped early: ${report.stopped}`);
  process.exit(1);
}
