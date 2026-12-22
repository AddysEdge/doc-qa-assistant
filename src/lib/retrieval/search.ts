import { countTokens } from "gpt-tokenizer/encoding/o200k_base";
import type { ClientBase, Pool } from "pg";
import { costUsd, type ModelPricing } from "../cost/pricing";
import { callWithBudget, type Budget } from "../cost/spend-guard";
import type { Embedder } from "../llm/embedder";
import { reciprocalRankFusion } from "./rrf";

/** "hybrid" fuses both rankings; the others use one method alone (eval experiment E2). */
export type RetrievalMode = "hybrid" | "vector" | "fts";

export interface SearchOptions {
  corpus: string;
  k: number;
  mode?: RetrievalMode;
  /**
   * How many results each method contributes before fusion. HNSW returns at most
   * hnsw.ef_search rows (default 40), so asking for more than 40 changes nothing.
   */
  candidates?: number;
  rrfK?: number;
  /** Cancels the query embedding (and stops it before it starts). */
  signal?: AbortSignal;
}

export interface SearchHit {
  id: string;
  docUrl: string;
  anchor: string;
  title: string;
  headingPath: string[];
  content: string;
  rrfScore: number;
  vectorRank: number | null;
  /** 1 - cosine distance. */
  vectorSimilarity: number | null;
  ftsRank: number | null;
  ftsScore: number | null;
}

interface SearchStepTimings {
  embeddingSpaceMs: number;
  queryTokenCountMs: number;
  passageLookupMs: number;
  budgetReserveMs: number;
  embeddingCallMs: number;
  budgetSettleMs: number;
}

export interface SearchTimings {
  embedMs: number;
  vectorMs: number;
  ftsMs: number;
  fuseMs: number;
  totalMs: number;
  /** Absent from older stored answers. Reserve, embedding and settle are included in embedMs. */
  steps?: SearchStepTimings;
}

export interface SearchResult {
  hits: SearchHit[];
  timings: SearchTimings & { steps: SearchStepTimings };
  /** Local o200k estimate of the query. */
  queryTokens: number;
  /** What the embedding provider reported (and bills) for the query. */
  queryEmbeddingTokens: number;
}

/** The corpus has no chunks yet: an operational problem, not a lack of evidence. */
export class CorpusNotReadyError extends Error {
  constructor(corpus: string) {
    super(`Corpus "${corpus}" has no chunks. Run: npm run ingest -- --yes --max-usd <cap>`);
    this.name = "CorpusNotReadyError";
  }
}

/** Throws if the corpus is empty, or was embedded with a different model or size. */
async function assertSameEmbeddingSpace(
  client: ClientBase | Pool,
  embedder: Embedder,
  corpus: string,
) {
  const { rows } = await client.query<{ model: string; dims: number }>(
    `SELECT DISTINCT embedding_model AS model, embedding_dims AS dims FROM chunks WHERE corpus = $1`,
    [corpus],
  );
  if (rows.length === 0) throw new CorpusNotReadyError(corpus);
  const mismatch = rows.find((r) => r.model !== embedder.model || r.dims !== embedder.dims);
  if (mismatch) {
    throw new Error(
      `Corpus "${corpus}" has ${mismatch.model}/${mismatch.dims} embeddings, but the query ` +
        `embedder is ${embedder.model}/${embedder.dims}. Re-ingest or change EMBED_MODEL.`,
    );
  }
}

/**
 * Vector search and full-text search, fused with reciprocal rank fusion. `mode` can turn either
 * method off; "fts" makes no embedding call at all. The reads are independent statements, so
 * `client` can be a pool, which holds no connection during the embedding call or the budget's
 * own transactions.
 */
export async function hybridSearch(
  client: ClientBase | Pool,
  embedder: Embedder,
  pricing: ModelPricing,
  budget: Budget,
  query: string,
  options: SearchOptions,
): Promise<SearchResult> {
  const { corpus, k, mode = "hybrid", candidates = 40, rrfK = 60, signal } = options;
  const started = performance.now();
  await assertSameEmbeddingSpace(client, embedder, corpus);

  let t = performance.now();
  const steps: SearchStepTimings = {
    embeddingSpaceMs: t - started,
    queryTokenCountMs: 0,
    passageLookupMs: 0,
    budgetReserveMs: 0,
    embeddingCallMs: 0,
    budgetSettleMs: 0,
  };
  const queryTokens = countTokens(query);
  steps.queryTokenCountMs = performance.now() - t;
  t = performance.now();
  let queryEmbeddingTokens = 0;
  let vector: { id: string; distance: number }[] = [];
  let embedMs = 0;
  let vectorMs = 0;
  if (mode !== "fts") {
    const queryVector = await callWithBudget(
      {
        async reserve(...args) {
          const start = performance.now();
          try {
            return await budget.reserve(...args);
          } finally {
            steps.budgetReserveMs += performance.now() - start;
          }
        },
        async settle(...args) {
          const start = performance.now();
          try {
            await budget.settle(...args);
          } finally {
            steps.budgetSettleMs += performance.now() - start;
          }
        },
      },
      {
        label: "embed query",
        worstCaseUsd: costUsd(pricing, embedder.tokenUpperBound(query)),
        signal,
      },
      async () => {
        const start = performance.now();
        try {
          const r = await embedder.embed([query], "query", { signal });
          queryEmbeddingTokens = r.totalTokens;
          return { value: r.vectors[0]!, actualUsd: costUsd(pricing, r.totalTokens) };
        } finally {
          steps.embeddingCallMs += performance.now() - start;
        }
      },
    );
    embedMs = performance.now() - t;

    t = performance.now();
    ({ rows: vector } = await client.query<{ id: string; distance: number }>(
      `SELECT id, embedding <=> $1::vector AS distance
         FROM chunks
        WHERE corpus = $2
        ORDER BY embedding <=> $1::vector
        LIMIT $3`,
      [`[${queryVector.join(",")}]`, corpus, candidates],
    ));
    vectorMs = performance.now() - t;
  }

  // plainto_tsquery ANDs every word, so a full question would match almost nothing.
  // Swapping & for | makes it "any of these words", and ts_rank_cd rewards matching more of them.
  t = performance.now();
  let fts: { id: string; score: number }[] = [];
  if (mode !== "vector") {
    ({ rows: fts } = await client.query<{ id: string; score: number }>(
      `SELECT c.id, ts_rank_cd(c.tsv, q.query) AS score
         FROM chunks c,
              (SELECT replace(plainto_tsquery('english', $1)::text, '&', '|')::tsquery AS query) q
        WHERE c.corpus = $2 AND c.tsv @@ q.query
        ORDER BY score DESC, c.id
        LIMIT $3`,
      [query, corpus, candidates],
    ));
  }
  const ftsMs = performance.now() - t;

  t = performance.now();
  // A method that's off contributes an empty ranking, so it never adds a rank of its own.
  const fused = reciprocalRankFusion([vector.map((r) => r.id), fts.map((r) => r.id)], rrfK).slice(
    0,
    k,
  );
  const fuseMs = performance.now() - t;

  t = performance.now();
  const { rows } = await client.query<
    Omit<SearchHit, "rrfScore" | "vectorRank" | "vectorSimilarity" | "ftsRank" | "ftsScore">
  >(
    `SELECT id, doc_url AS "docUrl", anchor, title, heading_path AS "headingPath", content
       FROM chunks WHERE id = ANY($1::bigint[])`,
    [fused.map((f) => f.id)],
  );
  steps.passageLookupMs = performance.now() - t;
  const byId = new Map(rows.map((r) => [r.id, r]));
  const distance = new Map(vector.map((r) => [r.id, r.distance]));
  const ftsScore = new Map(fts.map((r) => [r.id, r.score]));

  const hits = fused.map((f): SearchHit => {
    const row = byId.get(f.id);
    if (!row) throw new Error(`Chunk ${f.id} disappeared during search`);
    const d = distance.get(f.id);
    return {
      ...row,
      rrfScore: f.score,
      vectorRank: f.ranks[0] ?? null,
      vectorSimilarity: d === undefined ? null : 1 - d,
      ftsRank: f.ranks[1] ?? null,
      ftsScore: ftsScore.get(f.id) ?? null,
    };
  });

  return {
    hits,
    timings: { embedMs, vectorMs, ftsMs, fuseMs, totalMs: performance.now() - started, steps },
    queryTokens,
    queryEmbeddingTokens,
  };
}
