// The dataset's corpus checks against real pinned pages, ingested into the test database.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { corpusProblems } from "../../src/lib/eval/corpus-checks";
import { ingestPages } from "../../src/lib/ingest/ingest";
import { CONCURRENT_SOURCE, makeItem, makeUnanswerable } from "../helpers/eval-items";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";

let client: pg.Client;

beforeAll(async () => {
  client = new pg.Client({ connectionString: requireEnv("TEST_DATABASE_URL") });
  await client.connect();
  const { rows } = await client.query<{ db: string }>("SELECT current_database() AS db");
  if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
  await client.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
  await runMigrations(client, path.resolve("db/migrations"));
  const report = await ingestPages({
    client,
    corpus: "test",
    baseUrl: FIXTURE_BASE_URL,
    pages: FIXTURE_PAGES.map(fixturePage),
    embedder: createFakeEmbedder().embedder,
    pricing: { inputPerMTok: 0, outputPerMTok: 0 },
    guard: new SpendGuard(1),
  });
  if (report.stopped) throw new Error(report.stopped);
});

afterAll(async () => {
  await client?.end();
});

const check = async (...items: ReturnType<typeof makeItem>[]) =>
  (await corpusProblems(client, items, "test")).map((p) => `${p.severity}: ${p.message}`);

describe("corpusProblems", () => {
  it("accepts a verbatim quote at its section, across line breaks", async () => {
    expect(await check(makeItem())).toEqual([]);
    const spaced = makeItem({
      evidence: [
        {
          key_point: 0,
          source: CONCURRENT_SOURCE,
          quote: "building   indexes\nwithout locking out writes",
        },
      ],
    });
    expect(await check(spaced)).toEqual([]);
  });

  it("accepts a whole page as a gold source", async () => {
    const page = "https://www.postgresql.org/docs/18/sql-createindex.html";
    const item = makeItem({
      gold_sources: [page],
      evidence: [
        { key_point: 0, source: page, quote: "building indexes without locking out writes" },
      ],
    });
    expect(await check(item)).toEqual([]);
  });

  it("rejects a quote that isn't in the docs, and a section that doesn't exist", async () => {
    const wrongQuote = makeItem({
      evidence: [
        {
          key_point: 0,
          source: CONCURRENT_SOURCE,
          quote: "building indexes without any locks at all",
        },
      ],
    });
    expect((await check(wrongQuote)).join()).toMatch(/error: evidence 0 isn't verbatim/);
    const missing = `${CONCURRENT_SOURCE}-NOPE`;
    const noSection = makeItem({
      gold_sources: [missing],
      evidence: [
        { key_point: 0, source: missing, quote: "building indexes without locking out writes" },
      ],
    });
    expect((await check(noSection)).join()).toMatch(/gold source matches no chunk/);
  });

  it("rejects a question copied from the docs, whoever is recorded as its author", async () => {
    const question = "Does PostgreSQL support building indexes without locking out writes?";
    // "supports building indexes without locking out writes" is in the passage, 7 words; add one.
    const copied =
      "Is PostgreSQL said to support building indexes without locking out writes, i.e. the method invoked by CONCURRENTLY?";
    expect(await check(makeItem({ question }))).toEqual([]);
    const drafted = await check(
      makeItem({
        question: `${copied} postgresql supports building indexes without locking out writes`,
      }),
    );
    expect(drafted.join()).toMatch(/error: the question copies the docs/);
    const human = await check(
      makeItem({
        author: "human",
        question: `${copied} postgresql supports building indexes without locking out writes`,
      }),
    );
    expect(human.join()).toMatch(/error: the question copies the docs/);
  });

  it("only screens absent terms: a hit is a warning for the reviewer, never an error", async () => {
    expect(await check(makeUnanswerable({ absent_terms: ["Redis"] }))).toEqual([]);
    const present = await check(makeUnanswerable({ absent_terms: ["B-tree"] }));
    expect(present).toHaveLength(1);
    expect(present[0]).toMatch(/^warning: screening: absent term "B-tree" occurs in \d+ chunk/);
  });
});
