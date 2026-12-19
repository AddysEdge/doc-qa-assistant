import type { Pool } from "pg";
import type { EmbedInputType, Embedder } from "../llm/embedder";
import { pacedEmbedder, type PacingClock, type RequestPacing } from "../llm/paced-embedder";
import { sha256 } from "./dataset";

/**
 * The eval's query embedder: the cache in front of the paced provider, so only uncached requests
 * (and their retries) are spaced to the provider's limit, and cache hits return at once.
 */
export function evalQueryEmbedder(
  pool: Pool,
  provider: Embedder,
  pacing: RequestPacing,
  clock?: PacingClock,
): Embedder & { hits: () => number } {
  return cachedEmbedder(pool, pacedEmbedder(provider, pacing, clock));
}

/** A cache-only embedder's miss. Nothing was sent, so the spend guard settles it at $0. */
export class EmbeddingNotCachedError extends Error {
  readonly dispatched = false;
  readonly retryable = false;
  constructor() {
    super(
      "A query embedding isn't cached, and new embedding calls aren't allowed: nothing was sent",
    );
    this.name = "EmbeddingNotCachedError";
  }
}

/** The cached embeddings only: the provider is never called, and a miss throws. */
export function cacheOnlyEmbedder(
  pool: Pool,
  embedder: Pick<Embedder, "model" | "dims" | "tokenUpperBound">,
): Embedder & { hits: () => number } {
  return cachedEmbedder(pool, {
    model: embedder.model,
    dims: embedder.dims,
    tokenUpperBound: (text) => embedder.tokenUpperBound(text),
    embed: async () => {
      throw new EmbeddingNotCachedError();
    },
  });
}

/** The texts with no cached embedding for this model, dimensions and input type. Calls nothing. */
export async function uncachedTexts(
  pool: Pool,
  embedder: Pick<Embedder, "model" | "dims">,
  texts: string[],
  inputType: EmbedInputType,
): Promise<string[]> {
  const hashes = texts.map(sha256);
  const { rows } = await pool.query<{ hash: string }>(
    `SELECT content_hash AS hash FROM query_embeddings
      WHERE content_hash = ANY($1) AND model = $2 AND dims = $3 AND input_type = $4`,
    [hashes, embedder.model, embedder.dims, inputType],
  );
  const known = new Set(rows.map((r) => r.hash));
  return texts.filter((_, i) => !known.has(hashes[i]!));
}

/**
 * Reuses query embeddings across runs and experiments, stored in Postgres. A vector is reused
 * only for the same text, model, dimensions and input type, the rule chunk embeddings follow.
 * Repeated runs reuse embeddings this way; their answers are always fresh.
 */
export function cachedEmbedder(pool: Pool, embedder: Embedder): Embedder & { hits: () => number } {
  let hits = 0;
  return {
    model: embedder.model,
    dims: embedder.dims,
    tokenUpperBound: (text) => embedder.tokenUpperBound(text),
    hits: () => hits,
    async embed(texts, inputType, options) {
      const hashes = texts.map(sha256);
      const { rows } = await pool.query<{ hash: string; embedding: number[] }>(
        `SELECT content_hash AS hash, embedding FROM query_embeddings
          WHERE content_hash = ANY($1) AND model = $2 AND dims = $3 AND input_type = $4`,
        [hashes, embedder.model, embedder.dims, inputType],
      );
      const known = new Map(rows.map((r) => [r.hash, r.embedding]));
      const missing = [...new Set(hashes.filter((h) => !known.has(h)))];
      let totalTokens = 0;
      if (missing.length > 0) {
        const toEmbed = missing.map((h) => texts[hashes.indexOf(h)]!);
        const r = await embedder.embed(toEmbed, inputType, options);
        totalTokens = r.totalTokens;
        for (const [i, hash] of missing.entries()) {
          known.set(hash, r.vectors[i]!);
          await pool.query(
            `INSERT INTO query_embeddings (content_hash, model, dims, input_type, embedding)
             VALUES ($1, $2, $3, $4, $5) ON CONFLICT DO NOTHING`,
            [hash, embedder.model, embedder.dims, inputType, r.vectors[i]!],
          );
        }
      }
      hits += hashes.length - missing.length;
      return { vectors: hashes.map((h) => known.get(h)!), totalTokens };
    },
  };
}
