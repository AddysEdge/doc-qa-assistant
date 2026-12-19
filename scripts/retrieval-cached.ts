// Read-only development retrieval table. No provider client or key is constructed.
import { mkdir, writeFile } from "node:fs/promises";
import { parseArgs } from "node:util";
import pg from "pg";
import { format } from "prettier";
import { SpendGuard } from "../src/lib/cost/spend-guard";
import { pricingFor } from "../src/lib/cost/pricing";
import { loadDotEnv, requireEnv } from "../src/lib/env";
import { lockProblems } from "../src/lib/eval/dataset";
import { cacheOnlyEmbedder } from "../src/lib/eval/embed-cache";
import { configFor } from "../src/lib/eval/experiments";
import { loadDataset } from "../src/lib/eval/files";
import { evaluationBasis, qualifiedJudge } from "../src/lib/eval/qualification";
import { runRetrieval } from "../src/lib/eval/runner";
import { gitState } from "../src/lib/eval/report";

const { values } = parseArgs({ options: { run: { type: "boolean", default: false } } });
loadDotEnv();
const { items, lock, parseProblems } = await loadDataset();
if (!lock || parseProblems.some((p) => p.severity === "error") || lockProblems(items, lock).length)
  throw new Error("The frozen dataset must verify first");
const names = ["baseline", "k-4", "k-12", "vector-only", "fts-only"];
if (!values.run) {
  console.log(
    `Preview: ${names.join(", ")} on answerable dev items, cached queries only. No provider calls or database writes are possible. Add --run to measure.`,
  );
} else {
  const qualification = evaluationBasis(await qualifiedJudge());
  const pool = new pg.Pool({
    connectionString: requireEnv("DATABASE_URL"),
    options: "-c default_transaction_read_only=on",
    max: 2,
  });
  try {
    // A cache-only adapter can bill at most zero tokens; cache misses throw before any dispatch.
    const embedder = cacheOnlyEmbedder(pool, {
      model: "voyage-4",
      dims: 1024,
      tokenUpperBound: () => 0,
    });
    const configs = [];
    const git = gitState();
    for (const name of names) {
      const config = configFor(name);
      const result = await runRetrieval(
        { items: items.filter((i) => i.split === "dev"), config },
        {
          pool,
          embedder,
          embedPricing: pricingFor(embedder.model),
          budgetFor: () => new SpendGuard(0),
        },
      );
      configs.push({ config, ...result });
      console.log(
        `${name}: recall@${config.k} ${result.means.recallAtK?.toFixed(3)}, hit@${config.k} ${result.means.hitAtK?.toFixed(3)}, MRR ${result.means.mrr?.toFixed(3)}`,
      );
    }
    const report = {
      schema: 1,
      kind: "cached-retrieval-comparison",
      status: "complete",
      subset: "dev",
      includesTest: false,
      dataset: lock.datasetHash,
      git,
      qualification,
      projectProviderCalls: { generation: 0, tokenCount: 0, embedding: 0 },
      additionalProjectProviderSpendUsd: 0,
      cacheHits: embedder.hits(),
      configs,
    };
    const file = `eval/results/${new Date().toISOString().replace(/[:.]/g, "-")}-cached-retrieval-dev.json`;
    await mkdir("eval/results", { recursive: true });
    await writeFile(file, await format(JSON.stringify(report), { parser: "json" }), { flag: "wx" });
    console.log(
      `Wrote ${file}. Retrieval only: these results cannot select the answer configuration.`,
    );
  } finally {
    await pool.end();
  }
}
