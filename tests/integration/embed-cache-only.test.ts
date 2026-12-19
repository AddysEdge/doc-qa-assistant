// Cached query embeddings only (verify:live --no-new-embeddings): what's cached is found without a
// call, a miss is reported before anything runs, and a miss that slips through calls nothing and
// costs nothing.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { callWithBudget, SpendGuard } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { sha256 } from "../../src/lib/eval/dataset";
import {
  cacheOnlyEmbedder,
  EmbeddingNotCachedError,
  uncachedTexts,
} from "../../src/lib/eval/embed-cache";
import { createFakeEmbedder } from "../helpers/fake-embedder";

let pool: pg.Pool;
const { embedder } = createFakeEmbedder("fake-hash-v1");
const vector = Array.from({ length: embedder.dims }, (_, i) => (i === 0 ? 1 : 0));

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 2 });
  const { rows } = await pool.query<{ db: string }>("SELECT current_database() AS db");
  if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
  await pool.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
  const client = await pool.connect();
  try {
    await runMigrations(client, path.resolve("db/migrations"));
  } finally {
    client.release();
  }
  await pool.query(
    `INSERT INTO query_embeddings (content_hash, model, dims, input_type, embedding)
     VALUES ($1, $2, $3, 'query', $4)`,
    [sha256("cached?"), embedder.model, embedder.dims, vector],
  );
});

afterAll(async () => {
  await pool?.end();
});

describe("cached query embeddings only", () => {
  it("names the texts that aren't cached, for this model, size and input type", async () => {
    expect(await uncachedTexts(pool, embedder, ["cached?", "missing?"], "query")).toEqual([
      "missing?",
    ]);
    expect(await uncachedTexts(pool, embedder, ["cached?"], "document")).toEqual(["cached?"]);
    expect(
      await uncachedTexts(pool, { model: "voyage-4", dims: embedder.dims }, ["cached?"], "query"),
    ).toEqual(["cached?"]);
  });

  it("returns a cached vector without calling anything", async () => {
    const only = cacheOnlyEmbedder(pool, embedder);
    const r = await only.embed(["cached?"], "query");
    expect(r).toEqual({ vectors: [vector], totalTokens: 0 });
    expect(only.hits()).toBe(1);
  });

  it("refuses a miss as not sent, so the spend guard counts nothing for it", async () => {
    const guard = new SpendGuard(1);
    const only = cacheOnlyEmbedder(pool, embedder);
    const error = await callWithBudget(
      guard,
      { label: "embed query", worstCaseUsd: 0.001 },
      async () => ({ value: await only.embed(["missing?"], "query"), actualUsd: 0 }),
    ).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(EmbeddingNotCachedError);
    expect(guard.spentUsd).toBe(0);
    expect(await uncachedTexts(pool, embedder, ["missing?"], "query")).toEqual(["missing?"]);
  });
});
