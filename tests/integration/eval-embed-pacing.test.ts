// The eval's query embeddings against a provider limited to 3 requests a minute (Voyage without a
// payment method), through the eval's own retrieval loop, on the test database. A fake clock
// stands in for time; the fake provider rejects a 4th request inside any 60 s window with a 429.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { cachedEmbedder, evalQueryEmbedder } from "../../src/lib/eval/embed-cache";
import { CONFIGS } from "../../src/lib/eval/experiments";
import { runRetrieval } from "../../src/lib/eval/runner";
import { ingestPages } from "../../src/lib/ingest/ingest";
import type { Embedder } from "../../src/lib/llm/embedder";
import { ProviderError } from "../../src/lib/llm/errors";
import { VOYAGE_REDUCED_PACING } from "../../src/lib/llm/paced-embedder";
import { makeItem } from "../helpers/eval-items";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
const config = { ...CONFIGS.baseline!, corpus: "pace" };
const items = [
  "How can an index be built while the table keeps accepting writes?",
  "Which CREATE INDEX option avoids locking out writes?",
  "Can a B-tree index be built while inserts keep running?",
  "What lets CREATE INDEX run without blocking table writes?",
  "Does building an index concurrently take longer?",
].map((question, i) => makeItem({ id: `p${i + 1}`, split: "dev", question }));
let pool: pg.Pool;

function fakeClock() {
  let t = 0;
  const waits: number[] = [];
  return {
    waits,
    now: () => t,
    sleep: async (ms: number, signal?: AbortSignal) => {
      signal?.throwIfAborted();
      waits.push(ms);
      t += ms;
    },
  };
}

/** A fake Voyage that allows 3 request starts in any 60 s window and answers others with 429. */
function limitedProvider(clock: { now: () => number }) {
  const { embedder } = createFakeEmbedder("fake-hash-v1");
  const stats = { starts: [] as number[], accepted: 0, rejected: 0 };
  const provider: Embedder = {
    ...embedder,
    async embed(texts, inputType, options) {
      const at = clock.now();
      const recent = stats.starts.filter((s) => at - s < 60_000).length;
      stats.starts.push(at);
      if (recent >= 3) {
        stats.rejected++;
        throw new ProviderError("Voyage returned 429: reduced rate limits of 3 RPM", 429, true);
      }
      stats.accepted++;
      return embedder.embed(texts, inputType, options);
    },
  };
  return { provider, stats };
}

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 4 });
  const client = await pool.connect();
  try {
    const { rows } = await client.query<{ db: string }>("SELECT current_database() AS db");
    if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
    await client.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
    await runMigrations(client, path.resolve("db/migrations"));
    const report = await ingestPages({
      client,
      corpus: "pace",
      baseUrl: FIXTURE_BASE_URL,
      pages: FIXTURE_PAGES.map(fixturePage),
      embedder: createFakeEmbedder("fake-hash-v1").embedder,
      pricing: FREE,
      guard: new SpendGuard(1),
    });
    if (report.stopped) throw new Error(report.stopped);
  } finally {
    client.release();
  }
});

beforeEach(async () => {
  await pool.query("TRUNCATE query_embeddings");
});

afterAll(async () => {
  await pool?.end();
});

const retrieval = (embedder: Embedder) =>
  runRetrieval(
    { items, config },
    { pool, embedder, embedPricing: FREE, budgetFor: () => new SpendGuard(1) },
  );

describe("eval query embeddings under a 3-requests-a-minute limit", () => {
  it("unpaced, as the eval was wired before, the 4th uncached query is rejected", async () => {
    const clock = fakeClock();
    const { provider, stats } = limitedProvider(clock);
    await expect(retrieval(cachedEmbedder(pool, provider))).rejects.toThrow(/429/);
    expect(stats.accepted).toBe(3);
    expect(stats.rejected).toBe(3); // the 4th query and both of its retries
  }, 30_000);

  it("paced, every uncached query fits the limit and none is rejected", async () => {
    const clock = fakeClock();
    const { provider, stats } = limitedProvider(clock);
    const result = await retrieval(evalQueryEmbedder(pool, provider, VOYAGE_REDUCED_PACING, clock));
    expect(result.scores.map((s) => s.id)).toEqual(["p1", "p2", "p3", "p4", "p5"]);
    expect(stats.rejected).toBe(0);
    expect(stats.starts).toEqual([0, 21_000, 42_000, 63_000, 84_000]);
  });

  it("reuses cached vectors with no provider call and no wait, for the exact same cache key", async () => {
    const clock = fakeClock();
    const { provider, stats } = limitedProvider(clock);
    const embedder = evalQueryEmbedder(pool, provider, VOYAGE_REDUCED_PACING, clock);
    const first = await retrieval(embedder);
    const waitsAfterFirst = clock.waits.length;
    const second = await retrieval(embedder);
    expect(stats.starts).toHaveLength(5); // nothing new reached the provider
    expect(clock.waits).toHaveLength(waitsAfterFirst); // and nothing waited
    expect(second.scores).toEqual(first.scores);
    const { rows } = await pool.query(
      "SELECT model, dims, input_type, count(*)::int AS n FROM query_embeddings GROUP BY 1, 2, 3",
    );
    expect(rows).toEqual([{ model: "fake-hash-v1", dims: 1024, input_type: "query", n: 5 }]);
    // A different input type is a different key: it goes to the provider, paced.
    await embedder.embed([items[0]!.question], "document");
    expect(stats.starts).toHaveLength(6);
    expect(stats.rejected).toBe(0);
  });
});
