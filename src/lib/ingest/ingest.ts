import { createHash } from "node:crypto";
import type { ClientBase } from "pg";
import { costUsd, type ModelPricing } from "../cost/pricing";
import { callWithBudget, type Budget } from "../cost/spend-guard";
import type { Embedder } from "../llm/embedder";
import {
  chunkSection,
  DEFAULT_CHUNK_OPTIONS,
  embeddingText,
  type Chunk,
  type ChunkOptions,
} from "./chunk";
import { parsePage } from "./parse";

export interface PreparedChunk extends Chunk {
  position: number;
  text: string;
  contentHash: string;
}

/** Everything that determines a vector. Reuse requires all four to match. */
export interface EmbeddingIdentity {
  contentHash: string;
  model: string;
  dims: number;
  inputType: string;
}

export interface StoredEmbedding extends EmbeddingIdentity {
  /** pgvector text form, e.g. "[0.1,0.2]". */
  vector: string;
}

export type EmbeddingConfig = Omit<EmbeddingIdentity, "contentHash">;

export function prepareChunks(
  page: string,
  html: string,
  options = DEFAULT_CHUNK_OPTIONS,
): PreparedChunk[] {
  return parsePage(page, html)
    .flatMap((section) => chunkSection(section, options))
    .map((chunk, position) => {
      const text = embeddingText(chunk);
      const contentHash = createHash("sha256").update(text).digest("hex");
      return { ...chunk, position, text, contentHash };
    });
}

/**
 * Decides which chunks need a new embedding. A stored vector is reused only when its content
 * hash, model, dimensions and input type all equal the current ones.
 */
export function planEmbeddings(
  chunks: PreparedChunk[],
  config: EmbeddingConfig,
  stored: StoredEmbedding[],
): { reusable: Map<string, string>; toEmbed: PreparedChunk[] } {
  const reusable = new Map<string, string>();
  for (const s of stored) {
    if (s.model === config.model && s.dims === config.dims && s.inputType === config.inputType) {
      reusable.set(s.contentHash, s.vector);
    }
  }
  const toEmbed = new Map<string, PreparedChunk>(); // keyed by hash: identical texts embed once
  for (const chunk of chunks) {
    if (!reusable.has(chunk.contentHash)) toEmbed.set(chunk.contentHash, chunk);
  }
  return { reusable, toEmbed: [...toEmbed.values()] };
}

export interface BatchLimit {
  max: number;
  of: (chunk: PreparedChunk) => number;
}

/** Splits chunks into requests that stay within the item limit and every token limit. */
export function batchChunks(
  chunks: PreparedChunk[],
  maxItems: number,
  limits: BatchLimit[],
): PreparedChunk[][] {
  const batches: PreparedChunk[][] = [];
  let current: PreparedChunk[] = [];
  let totals = limits.map(() => 0);
  for (const chunk of chunks) {
    const sizes = limits.map((limit) => limit.of(chunk));
    const overflows = limits.some((limit, i) => totals[i]! + sizes[i]! > limit.max);
    if (current.length > 0 && (current.length >= maxItems || overflows)) {
      batches.push(current);
      current = [];
      totals = limits.map(() => 0);
    }
    current.push(chunk);
    totals = totals.map((total, i) => total + sizes[i]!);
  }
  if (current.length > 0) batches.push(current);
  return batches;
}

export interface IngestOptions {
  client: ClientBase;
  corpus: string;
  baseUrl: string;
  pages: { page: string; html: string }[];
  embedder: Embedder;
  pricing: ModelPricing;
  /** Every batch reserves its guaranteed upper bound here first: a SpendGuard, or a ledger row stacked on one. */
  guard: Budget;
  chunkOptions?: ChunkOptions;
  /** Report what would be embedded and its estimated cost, then stop before any paid call. */
  dryRun?: boolean;
  maxBatchItems?: number;
  /** Compared with the embedder's token upper bound, so it also caps the real request size. */
  maxBatchTokens?: number;
  /** Caps each batch's local o200k estimate, e.g. to fit a tokens-per-minute limit. */
  maxBatchEstimatedTokens?: number;
  /** Caps each batch's total characters, for limits a provider may count by text size. */
  maxBatchChars?: number;
  /** Minimum time between the starts of two embedding requests, retries included. */
  minIntervalMs?: number;
  /** How long to wait before retrying a failed request. */
  retryBackoffMs?: (retry: number) => number;
  log?: (line: string) => void;
}

export interface BatchReport {
  items: number;
  /** Local o200k count. */
  estimatedTokens: number;
  /** The embedder's guaranteed upper bound; this is what was reserved. */
  tokenUpperBound: number;
  providerTokens: number;
  ms: number;
}

export interface IngestReport {
  pages: number;
  chunks: number;
  reused: number;
  /** Chunks that needed an embedding. */
  toEmbed: number;
  estimatedTokens: number;
  estimatedUsd: number;
  tokenUpperBound: number;
  /** Provider-reported totals over completed batches. Zero on a dry run. */
  actualTokens: number;
  actualUsd: number;
  batches: BatchReport[];
  /** Set when the run stopped early. Pages finished before that stay written. */
  stopped?: string;
}

async function loadStoredEmbeddings(
  client: ClientBase,
  hashes: string[],
): Promise<StoredEmbedding[]> {
  const { rows } = await client.query<StoredEmbedding>(
    `SELECT DISTINCT ON (content_hash, embedding_model, embedding_dims, embedding_input_type)
            content_hash AS "contentHash", embedding_model AS model, embedding_dims AS dims,
            embedding_input_type AS "inputType", embedding::text AS vector
       FROM chunks
      WHERE content_hash = ANY($1::text[])`,
    [hashes],
  );
  return rows;
}

/** Replaces a page's chunks in one transaction, so a page is never half-written. */
async function writePage(
  client: ClientBase,
  options: IngestOptions,
  page: string,
  chunks: PreparedChunk[],
  vectors: Map<string, string>,
  config: EmbeddingConfig,
): Promise<void> {
  await client.query("BEGIN");
  try {
    await client.query("DELETE FROM chunks WHERE corpus = $1 AND page = $2", [
      options.corpus,
      page,
    ]);
    for (const c of chunks) {
      await client.query(
        `INSERT INTO chunks (corpus, page, position, doc_url, anchor, title, heading_path, context,
                             content, content_hash, token_count, embedding, embedding_model,
                             embedding_dims, embedding_input_type)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)`,
        [
          options.corpus,
          page,
          c.position,
          new URL(page, options.baseUrl).href,
          c.anchor,
          c.title,
          c.headingPath,
          c.context,
          c.content,
          c.contentHash,
          c.tokenCount,
          vectors.get(c.contentHash),
          config.model,
          config.dims,
          config.inputType,
        ],
      );
    }
    await client.query("COMMIT");
  } catch (err) {
    await client.query("ROLLBACK");
    throw err;
  }
}

/**
 * Parses, chunks and embeds the pages, then stores them. It's idempotent: a rerun embeds only
 * chunks without a matching stored vector, and each page is written as soon as its vectors exist.
 */
export async function ingestPages(options: IngestOptions): Promise<IngestReport> {
  const { client, embedder, pricing, guard, log = () => {} } = options;
  const config: EmbeddingConfig = {
    model: embedder.model,
    dims: embedder.dims,
    inputType: "document",
  };

  const pages = options.pages.map(({ page, html }) => ({
    page,
    chunks: prepareChunks(page, html, options.chunkOptions),
  }));
  const allChunks = pages.flatMap((p) => p.chunks);
  const stored = await loadStoredEmbeddings(client, [
    ...new Set(allChunks.map((c) => c.contentHash)),
  ]);
  const { reusable, toEmbed } = planEmbeddings(allChunks, config, stored);

  const bound = new Map(toEmbed.map((c) => [c.contentHash, embedder.tokenUpperBound(c.text)]));
  const boundOf = (c: PreparedChunk) => bound.get(c.contentHash) ?? 0;
  const sum = (chunks: PreparedChunk[], of: (c: PreparedChunk) => number) =>
    chunks.reduce((total, c) => total + of(c), 0);

  const estimatedTokens = sum(toEmbed, (c) => c.tokenCount);
  const report: IngestReport = {
    pages: pages.length,
    chunks: allChunks.length,
    reused: allChunks.length - allChunks.filter((c) => !reusable.has(c.contentHash)).length,
    toEmbed: toEmbed.length,
    estimatedTokens,
    estimatedUsd: costUsd(pricing, estimatedTokens),
    tokenUpperBound: sum(toEmbed, boundOf),
    actualTokens: 0,
    actualUsd: 0,
    batches: [],
  };
  if (options.dryRun) return report;

  const written = new Set<string>();
  const writeReadyPages = async () => {
    for (const { page, chunks } of pages) {
      if (written.has(page) || !chunks.every((c) => reusable.has(c.contentHash))) continue;
      await writePage(client, options, page, chunks, reusable, config);
      written.add(page);
    }
  };

  const limits: BatchLimit[] = [{ max: options.maxBatchTokens ?? 100_000, of: boundOf }];
  if (options.maxBatchEstimatedTokens !== undefined) {
    limits.push({ max: options.maxBatchEstimatedTokens, of: (c) => c.tokenCount });
  }
  if (options.maxBatchChars !== undefined) {
    limits.push({ max: options.maxBatchChars, of: (c) => c.text.length });
  }
  const batches = batchChunks(toEmbed, options.maxBatchItems ?? 500, limits);

  // Keeps request starts at least minIntervalMs apart, to respect a requests-per-minute limit.
  // setTimeout can fire early as performance.now() sees it (Node times it from the event loop's
  // cached clock; CI once saw a 38.4 ms gap for 40), so it waits again until the interval has
  // really passed.
  let lastRequestAt = Number.NEGATIVE_INFINITY;
  const pace = async () => {
    const due = lastRequestAt + (options.minIntervalMs ?? 0);
    for (let wait = due - performance.now(); wait > 0; wait = due - performance.now()) {
      await new Promise((resolve) => setTimeout(resolve, wait));
    }
    lastRequestAt = performance.now();
  };

  try {
    await writeReadyPages();
    for (const [i, batch] of batches.entries()) {
      const label = `embed batch ${i + 1}/${batches.length}`;
      const batchBound = sum(batch, boundOf);
      const { r, ms } = await callWithBudget(
        guard,
        {
          label,
          worstCaseUsd: costUsd(pricing, batchBound),
          ...(options.retryBackoffMs && { backoffMs: options.retryBackoffMs }),
        },
        async () => {
          await pace();
          const started = performance.now();
          const r = await embedder.embed(
            batch.map((c) => c.text),
            "document",
          );
          const ms = Math.round(performance.now() - started);
          return { value: { r, ms }, actualUsd: costUsd(pricing, r.totalTokens) };
        },
      );
      batch.forEach((c, j) => reusable.set(c.contentHash, `[${r.vectors[j]!.join(",")}]`));
      report.actualTokens += r.totalTokens;
      report.batches.push({
        items: batch.length,
        estimatedTokens: sum(batch, (c) => c.tokenCount),
        tokenUpperBound: batchBound,
        providerTokens: r.totalTokens,
        ms,
      });
      log(`${label}: ${batch.length} chunks, ${r.totalTokens} tokens (bound ${batchBound})`);
      await writeReadyPages();
    }
    await client.query("DELETE FROM chunks WHERE corpus = $1 AND NOT (page = ANY($2::text[]))", [
      options.corpus,
      pages.map((p) => p.page),
    ]);
  } catch (err) {
    // Stop, but still report: pages written so far are complete, and a rerun reuses them.
    report.stopped = err instanceof Error ? err.message : String(err);
  }
  report.actualUsd = costUsd(pricing, report.actualTokens);
  return report;
}
