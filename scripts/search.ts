// npm run search -- "how do I build an index without blocking writes?" [--k 8]
import { parseArgs } from "node:util";
import pg from "pg";
import { costUsd, pricingFor } from "../src/lib/cost/pricing";
import { SpendGuard } from "../src/lib/cost/spend-guard";
import { loadDotEnv, requireEnv } from "../src/lib/env";
import { EMBEDDING_DIMS } from "../src/lib/llm/embedder";
import { createVoyageEmbedder } from "../src/lib/llm/voyage";
import { hybridSearch } from "../src/lib/retrieval/search";
import { countTokens } from "gpt-tokenizer/encoding/o200k_base";

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    k: { type: "string", default: "8" },
    corpus: { type: "string", default: "main" },
  },
});
const question = positionals.join(" ").trim();
if (question === "") throw new Error('Usage: npm run search -- "your question"');
loadDotEnv();

const model = requireEnv("EMBED_MODEL");
const pricing = pricingFor(model);
const guard = new SpendGuard(0.01);
const embedder = createVoyageEmbedder({
  apiKey: requireEnv("VOYAGE_API_KEY"),
  model,
  dims: EMBEDDING_DIMS,
});
const estimate = countTokens(question);
console.log(
  `Query embedding: ~${estimate} tokens ≈ $${costUsd(pricing, estimate).toFixed(7)} (cap $${guard.capUsd})\n`,
);

const client = new pg.Client({ connectionString: requireEnv("DATABASE_URL") });
await client.connect();
try {
  const { hits, timings } = await hybridSearch(client, embedder, pricing, guard, question, {
    corpus: values.corpus,
    k: Number(values.k),
  });
  hits.forEach((hit, i) => {
    const vector = hit.vectorRank
      ? `#${hit.vectorRank} sim ${hit.vectorSimilarity?.toFixed(3)}`
      : "-";
    const fts = hit.ftsRank ? `#${hit.ftsRank} rank ${hit.ftsScore?.toFixed(3)}` : "-";
    console.log(`${i + 1}. rrf ${hit.rrfScore.toFixed(4)} | vector ${vector} | fts ${fts}`);
    console.log(`   ${hit.headingPath.join(" > ")}`);
    console.log(`   ${hit.docUrl}#${hit.anchor}`);
    console.log(`   ${hit.content.slice(0, 160).replace(/\s+/g, " ")}…\n`);
  });
  const ms = (n: number) => `${n.toFixed(1)} ms`;
  console.log(
    `Timings: embed ${ms(timings.embedMs)}, vector ${ms(timings.vectorMs)}, fts ${ms(timings.ftsMs)}, ` +
      `fuse ${ms(timings.fuseMs)}, total ${ms(timings.totalMs)}. Spent $${guard.spentUsd}.`,
  );
} finally {
  await client.end();
}
