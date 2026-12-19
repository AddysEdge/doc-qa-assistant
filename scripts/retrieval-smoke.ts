import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { parseArgs } from "node:util";
import pg from "pg";
import { LedgerBudget } from "../src/lib/cost/ledger";
import { pricingFor } from "../src/lib/cost/pricing";
import { meterBudget, SpendGuard, stackBudgets } from "../src/lib/cost/spend-guard";
import { requireEnv } from "../src/lib/env";
import { canonicalJson, lockProblems, type EvalItem } from "../src/lib/eval/dataset";
import { cacheOnlyEmbedder } from "../src/lib/eval/embed-cache";
import { readEvalConfig } from "../src/lib/eval/eval-config";
import { configFor } from "../src/lib/eval/experiments";
import { loadDataset } from "../src/lib/eval/files";
import {
  BASELINE_FILE,
  GATE_CONFIG_FILE,
  type GateBaseline,
  type GateConfig,
} from "../src/lib/eval/gate";
import { corpusIdentity } from "../src/lib/eval/identity";
import { percentile } from "../src/lib/eval/metrics";
import { gitState } from "../src/lib/eval/report";
import { voyageTokenUpperBound } from "../src/lib/llm/voyage";
import { hybridSearch } from "../src/lib/retrieval/search";

const { values } = parseArgs({ options: { out: { type: "string" } } });
if (!values.out) throw new Error("Pass --out <artifact directory>");
const out = values.out;
const connectionString = requireEnv("DIAGNOSTIC_DATABASE_URL");
if (new URL(connectionString).pathname !== "/docqa_retrieval_diagnostic") {
  throw new Error("Restore the gate data into a fresh docqa_retrieval_diagnostic database first");
}

const [{ items, lock, parseProblems }, baselineText, gateText] = await Promise.all([
  loadDataset(),
  readFile(BASELINE_FILE, "utf8"),
  readFile(GATE_CONFIG_FILE, "utf8"),
]);
const baseline: GateBaseline = JSON.parse(baselineText);
const gate: GateConfig = JSON.parse(gateText);
const identity = baseline.executionIdentity;
if (
  !identity ||
  !lock ||
  lock.datasetHash !== baseline.dataset ||
  parseProblems.some((p) => p.severity === "error") ||
  lockProblems(items, lock).length
) {
  throw new Error("The frozen dataset and gate baseline must verify first");
}
const git = gitState();
const smokeIds = new Set(lock.smoke);
const smoke = items.filter((i) => smokeIds.has(i.id));
if (smoke.length !== baseline.items || smoke.length !== lock.smoke.length) {
  throw new Error("Expected the baseline's complete smoke subset");
}
const queryEmbedder = identity.queryEmbedder;
const config = configFor(baseline.config);
if (canonicalJson(config) !== canonicalJson(identity.config) || config.mode === "fts") {
  throw new Error("Expected the baseline's vector retrieval configuration");
}

const budgetName = "retrieval-smoke-diagnostic";
const opts = { connectionString, max: 4 };
const { requestCapUsd } = readEvalConfig({});
const pricing = pricingFor(queryEmbedder.model);

async function measure(pool: pg.Pool, client: pg.PoolClient, item: EvalItem) {
  const cache = cacheOnlyEmbedder(pool, {
    ...queryEmbedder,
    tokenUpperBound: voyageTokenUpperBound,
  });
  const budget = meterBudget(
    stackBudgets([new SpendGuard(requestCapUsd), new LedgerBudget(pool, budgetName)]),
  );
  const { timings, hits, queryEmbeddingTokens } = await hybridSearch(
    client,
    cache,
    pricing,
    budget.budget,
    item.question,
    config,
  );
  if (cache.hits() !== 1 || queryEmbeddingTokens !== 0 || budget.countedUsd() !== 0) {
    throw new Error(`Expected one free cache hit for ${item.id}`);
  }
  const { steps, ...totals } = timings;
  const { budgetReserveMs, embeddingCallMs, budgetSettleMs, ...retrievalSteps } = steps;
  return {
    id: item.id,
    timings: { ...totals, ...retrievalSteps },
    embedding: {
      reserveMs: budgetReserveMs,
      cacheLookupMs: embeddingCallMs,
      settleMs: budgetSettleMs,
    },
    passages: hits.length,
  };
}

async function save(name: string, report: unknown) {
  await writeFile(join(out, name), JSON.stringify(report, null, 2) + "\n", { flag: "wx" });
}

await mkdir(out, { recursive: true });
const pool = new pg.Pool(opts);
const selected = new Set<string>();
try {
  const db = (
    await pool.query<{ name: string; postgres: string; pgvector: string }>(
      `SELECT current_database() AS name, version() AS postgres,
       (SELECT extversion FROM pg_extension WHERE extname = 'vector') AS pgvector`,
    )
  ).rows[0];
  if (db?.name !== "docqa_retrieval_diagnostic")
    throw new Error("Expected the diagnostic database");
  const corpusClient = await pool.connect();
  const corpus = await corpusIdentity(corpusClient, config.corpus).finally(() =>
    corpusClient.release(),
  );
  if (canonicalJson(corpus) !== canonicalJson(identity.corpus)) {
    throw new Error("Restored corpus does not match the hosted baseline");
  }
  await LedgerBudget.create(pool, budgetName, gate.costCapUsd);
  const client = await pool.connect();
  const passes = [];
  try {
    for (const pass of ["first", "warm"]) {
      const samples = [];
      for (const item of smoke) samples.push(await measure(pool, client, item));
      const totals = samples.map((s) => s.timings.totalMs);
      const slowest = [...samples]
        .sort((a, b) => b.timings.totalMs - a.timings.totalMs)
        .slice(0, 2);
      for (const sample of slowest) selected.add(sample.id);
      const p50Ms = percentile(totals, 50)!;
      const p95Ms = percentile(totals, 95)!;
      passes.push({
        pass,
        cacheHits: samples.length,
        p50Ms,
        p95Ms,
        slowest: slowest.map((s) => s.id),
        samples,
      });
      console.log(
        `${pass}: ${samples.length} cache hits, p50 ${p50Ms.toFixed(2)} ms, p95 ${p95Ms.toFixed(2)} ms`,
      );
    }
  } finally {
    client.release();
  }
  const ledger = await LedgerBudget.status(pool, budgetName);
  if (
    ledger?.settledCalls !== smoke.length * passes.length ||
    ledger.spentUsd !== 0 ||
    ledger.openReservations !== 0
  ) {
    throw new Error("Expected one zero-cost settlement per retrieval");
  }
  await save("timings.json", {
    schema: 1,
    kind: "smoke-retrieval-diagnostic",
    git,
    dataset: lock.datasetHash,
    corpus,
    config,
    queryEmbedder,
    baseline: baseline.source,
    env: {
      platform: process.platform,
      node: process.version,
      postgres: db.postgres,
      pgvector: db.pgvector,
      runnerImage: process.env.ImageVersion,
      runId: process.env.GITHUB_RUN_ID,
      attempt: process.env.GITHUB_RUN_ATTEMPT,
      trial: process.env.DIAGNOSTIC_TRIAL,
      dataRelease: process.env.GATE_DATA_RELEASE,
      databaseImage: process.env.DIAGNOSTIC_DATABASE_IMAGE,
    },
    providerCalls: { embedding: 0, generation: 0, tokenCount: 0 },
    ledger,
    passes,
  });
} finally {
  await pool.end();
}

// Replay separately so PostgreSQL's plan logging cannot inflate the measured passes.
const explainPool = new pg.Pool({
  ...opts,
  options:
    "-c session_preload_libraries=auto_explain -c auto_explain.log_min_duration=0 " +
    "-c auto_explain.log_level=notice -c auto_explain.log_analyze=on -c auto_explain.log_buffers=on " +
    "-c auto_explain.log_timing=off -c auto_explain.log_parameter_max_length=0",
});
let plans: string[] = [];
explainPool.on("connect", (client) => {
  client.on("notice", (notice) => {
    if (notice.message?.startsWith("duration:") && notice.message.includes("  plan:\n")) {
      plans.push(notice.message);
    }
  });
});
try {
  const client = await explainPool.connect();
  try {
    const replays = [];
    // Also capture plans for the two outliers from the hosted candidate trial.
    for (const item of smoke.filter(
      (i) => selected.has(i.id) || i.id === "d008" || i.id === "d072",
    )) {
      plans = [];
      const replay = await measure(explainPool, client, item);
      if (plans.length === 0) throw new Error(`Postgres returned no plans for ${item.id}`);
      replays.push({ ...replay, plans });
    }
    await save("plans.json", { schema: 1, replays });
  } finally {
    client.release();
  }
} finally {
  await explainPool.end();
}
