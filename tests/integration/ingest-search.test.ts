import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { ingestPages } from "../../src/lib/ingest/ingest";
import { hybridSearch } from "../../src/lib/retrieval/search";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
const pages = FIXTURE_PAGES.map(fixturePage);
let client: pg.Client;

beforeAll(async () => {
  client = new pg.Client({ connectionString: requireEnv("TEST_DATABASE_URL") });
  await client.connect();
  const { rows } = await client.query<{ db: string }>("SELECT current_database() AS db");
  const db = rows[0]?.db ?? "";
  if (!db.endsWith("_test")) throw new Error(`Refusing to wipe non-test database "${db}"`);
  await client.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
  await runMigrations(client, path.resolve("db/migrations"));
});

afterAll(async () => {
  await client?.end();
});

const ingest = (embedder: ReturnType<typeof createFakeEmbedder>["embedder"]) =>
  ingestPages({
    client,
    corpus: "test",
    baseUrl: FIXTURE_BASE_URL,
    pages,
    embedder,
    pricing: FREE,
    guard: new SpendGuard(1),
  });

const search = (embedder: ReturnType<typeof createFakeEmbedder>["embedder"], query: string) =>
  hybridSearch(client, embedder, FREE, new SpendGuard(1), query, { corpus: "test", k: 8 });

// These tests run in order and share one database.
describe("ingestion and hybrid search with a fake embedder", () => {
  const v1 = createFakeEmbedder("fake-hash-v1");

  it("stores every chunk of every page", async () => {
    const report = await ingest(v1.embedder);
    expect(report.pages).toBe(3);
    expect(report.toEmbed).toBe(report.chunks);
    expect(report.stopped).toBeUndefined();
    expect(report.actualTokens).toBeLessThanOrEqual(report.tokenUpperBound);
    const { rows } = await client.query<{ n: string }>(
      "SELECT count(*) AS n FROM chunks WHERE corpus = 'test'",
    );
    expect(Number(rows[0]?.n)).toBe(report.chunks);
  });

  it("embeds nothing when run again", async () => {
    const callsBefore = v1.stats.calls;
    const report = await ingest(v1.embedder);
    expect(report.toEmbed).toBe(0);
    expect(report.reused).toBe(report.chunks);
    expect(v1.stats.calls).toBe(callsBefore);
  });

  // The fake embedder only counts shared words, so this checks the mechanics (both methods find
  // the section and fusion keeps it), not ranking quality. That's measured with real embeddings.
  it("finds the B-tree section for a B-tree question, through both methods", async () => {
    const { hits } = await search(
      v1.embedder,
      "Which index type handles equality and range queries on sortable data?",
    );
    const btree = hits.find((h) => h.anchor === "INDEXES-TYPES-BTREE");
    expect(btree).toBeDefined();
    expect(btree?.vectorRank).not.toBeNull();
    expect(btree?.ftsRank).not.toBeNull();
  });

  it("finds the concurrent-build section for a question about not blocking writes", async () => {
    const { hits, timings } = await search(
      v1.embedder,
      "How do I build an index concurrently without locking out writes?",
    );
    expect(hits.map((h) => h.anchor)).toContain("SQL-CREATEINDEX-CONCURRENTLY");
    for (const ms of Object.values(timings.steps)) {
      expect(ms).toBeGreaterThan(0);
      expect(ms).toBeLessThan(timings.totalMs);
    }
  });

  it("re-embeds everything when the embedding model changes", async () => {
    const v2 = createFakeEmbedder("fake-hash-v2");
    const report = await ingest(v2.embedder);
    expect(report.toEmbed).toBe(report.chunks);
    expect(report.stopped).toBeUndefined();
    expect(report.actualTokens).toBeLessThanOrEqual(report.tokenUpperBound);
    expect(v2.stats.texts).toBe(report.chunks);
  });

  it("refuses to search with a query embedder that doesn't match the stored vectors", async () => {
    await expect(search(v1.embedder, "B-tree")).rejects.toThrow(/fake-hash-v2\/1024 embeddings/);
  });

  it("keeps requests at least minIntervalMs apart and caps each batch's estimate", async () => {
    const paced = createFakeEmbedder("fake-paced");
    const report = await ingestPages({
      client,
      corpus: "paced",
      baseUrl: FIXTURE_BASE_URL,
      pages,
      embedder: paced.embedder,
      pricing: FREE,
      guard: new SpendGuard(1),
      maxBatchEstimatedTokens: 2000,
      minIntervalMs: 40,
    });
    expect(report.stopped).toBeUndefined();
    expect(report.batches.length).toBeGreaterThan(2);
    for (const b of report.batches) expect(b.estimatedTokens).toBeLessThanOrEqual(2000);
    const gaps = paced.stats.callTimes.slice(1).map((t, i) => t - paced.stats.callTimes[i]!);
    // The pacer re-waits when a timer fires early, so a gap is 40 ms less at most the
    // microseconds between its own stamp and this fake's.
    for (const gap of gaps) expect(gap).toBeGreaterThanOrEqual(39.9);
  });

  it("caps each batch's characters when asked, for limits counted by text size", async () => {
    const sized = createFakeEmbedder("fake-sized");
    const report = await ingestPages({
      client,
      corpus: "sized",
      baseUrl: FIXTURE_BASE_URL,
      pages,
      embedder: sized.embedder,
      pricing: FREE,
      guard: new SpendGuard(1),
      maxBatchChars: 6000,
    });
    expect(report.stopped).toBeUndefined();
    expect(sized.stats.batchChars.length).toBeGreaterThan(3);
    for (const chars of sized.stats.batchChars) expect(chars).toBeLessThanOrEqual(6000);
  });

  it("stops embedding after a batch bills more than it reserved, keeping finished pages", async () => {
    const overbilling = createFakeEmbedder("fake-overbill", 1024, { usageMultiplier: 2 });
    const report = await ingestPages({
      client,
      corpus: "overbill",
      baseUrl: FIXTURE_BASE_URL,
      pages,
      embedder: overbilling.embedder,
      pricing: { inputPerMTok: 1, outputPerMTok: 0 },
      guard: new SpendGuard(100),
      maxBatchItems: 5,
    });
    expect(report.stopped).toMatch(/more than its .* reservation/);
    expect(overbilling.stats.calls).toBe(1); // no call after the overrun
    expect(report.batches).toHaveLength(1);
    const { rows } = await client.query<{ n: string }>(
      "SELECT count(*) AS n FROM chunks WHERE corpus = 'overbill'",
    );
    expect(Number(rows[0]?.n)).toBeLessThan(report.chunks);
  });
});
