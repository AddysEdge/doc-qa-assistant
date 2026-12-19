// Combines ingest result files into one full-run comparison, and checks the stored corpus.
//   npm run ingest:summary -- results/ingest/<run 1>.json results/ingest/<run 2>.json ...
// The estimate and the provider count are both summed over the batches that were actually sent,
// so a chunk embedded twice (a page cut off by a stopped run) is counted on both sides. Error uses
// the SPEC formula: (estimated - provider) / provider, and M2 passes if its magnitude is ≤ 10%.
// Writes results/ingest/summary-<timestamp>.json. No keys.
import { execFileSync } from "node:child_process";
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import pg from "pg";
import { loadDotEnv, requireEnv } from "../src/lib/env";
import type { Manifest } from "../src/lib/ingest/fetch";

interface RunFile {
  status: string;
  finishedAt: string;
  embedding: { model: string; dims: number };
  batches: { estimatedTokens: number; providerTokens: number; tokenUpperBound: number }[];
  costUsdAtListPrice: { spentPerGuard: number; cap: number; pricePerMTok: number };
}

const files = process.argv.slice(2);
if (files.length === 0) throw new Error("Usage: npm run ingest:summary -- <result file> ...");
loadDotEnv();

const runs = await Promise.all(
  files.map(async (file) => ({ file, run: JSON.parse(await readFile(file, "utf8")) as RunFile })),
);
const batches = runs.flatMap(({ run }) => run.batches);
const estimated = batches.reduce((sum, b) => sum + b.estimatedTokens, 0);
const provider = batches.reduce((sum, b) => sum + b.providerTokens, 0);
const errorPct = provider > 0 ? ((estimated - provider) / provider) * 100 : null;
const pricePerMTok = runs[0]!.run.costUsdAtListPrice.pricePerMTok;

const manifest = JSON.parse(await readFile("corpus/manifest.json", "utf8")) as Manifest;
const client = new pg.Client({ connectionString: requireEnv("DATABASE_URL") });
await client.connect();
const { rows } = await client.query<{ pages: string; chunks: string; spaces: string }>(
  `SELECT count(DISTINCT page) AS pages, count(*) AS chunks,
          string_agg(DISTINCT embedding_model || '/' || embedding_dims, ',') AS spaces
     FROM chunks WHERE corpus = 'main'`,
);
const { rows: missing } = await client.query<{ page: string }>(
  `SELECT p.page FROM unnest($1::text[]) AS p(page)
    WHERE NOT EXISTS (SELECT 1 FROM chunks c WHERE c.corpus = 'main' AND c.page = p.page)`,
  [manifest.pages.map((p) => p.page)],
);
await client.end();

const summary = {
  kind: "ingest-summary",
  createdAt: new Date().toISOString(),
  git: { commit: execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim() },
  runs: runs.map(({ file, run }) => ({
    file: file.replaceAll("\\", "/"),
    status: run.status,
    batches: run.batches.length,
    spentPerGuardUsd: run.costUsdAtListPrice.spentPerGuard,
  })),
  sentBatches: batches.length,
  tokens: {
    estimatedLocalO200k: estimated,
    providerReported: provider,
    errorPct: errorPct === null ? null : Number(errorPct.toFixed(2)),
    withinTenPercent: errorPct === null ? null : Math.abs(errorPct) <= 10,
    everyBatchWithinBound: batches.every((b) => b.providerTokens <= b.tokenUpperBound),
  },
  costUsdAtListPrice: {
    pricePerMTok,
    estimated: (estimated * pricePerMTok) / 1_000_000,
    providerReported: (provider * pricePerMTok) / 1_000_000,
    note: "List price. Billed amounts weren't verified; Voyage free-tier tokens may make them $0.",
  },
  // Sums what each run's guard counted (failed attempts at their full reservation).
  guardCountedUsd: runs.reduce((sum, { run }) => sum + run.costUsdAtListPrice.spentPerGuard, 0),
  storedCorpus: {
    manifestPages: manifest.pages.length,
    pagesWithChunks: Number(rows[0]?.pages ?? 0),
    chunks: Number(rows[0]?.chunks ?? 0),
    embeddingSpaces: rows[0]?.spaces ?? null,
    // Pages that legitimately have no chunks (table-of-contents pages) are listed here too.
    manifestPagesWithoutChunks: missing.map((m) => m.page),
  },
};

const out = path.join(
  "results",
  "ingest",
  `summary-${summary.createdAt.replace(/[:.]/g, "-")}.json`,
);
await writeFile(out, JSON.stringify(summary, null, 2) + "\n");
console.log(JSON.stringify(summary.tokens), JSON.stringify(summary.storedCorpus));
console.log(`Summary written to ${out}`);
