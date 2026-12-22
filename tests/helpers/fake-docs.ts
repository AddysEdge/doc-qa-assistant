import pg from "pg";
import type { SearchHit } from "../../src/lib/retrieval/search";
import { createFakeDatabase } from "./fake-database";
import { createFakeEmbedder } from "./fake-embedder";

export type Passage = Pick<
  SearchHit,
  "id" | "docUrl" | "anchor" | "title" | "headingPath" | "content"
>;

export const DOCS = "https://docs.test/18/";

const page = (docUrl: string, title: string, contents: string[], firstId: number): Passage[] =>
  contents.map((content, i) => ({
    id: String(firstId + i),
    docUrl: DOCS + docUrl,
    anchor: `P${i + 1}`,
    title,
    headingPath: [title, `Part ${i + 1}`],
    content,
  }));

/** Where the answers to the synthetic questions are. */
export const GOLD = {
  slots: `${DOCS}slots.html#P1`,
  vacuum: `${DOCS}vacuum.html#P1`,
  parallel: `${DOCS}parallel.html#P1`,
};

/**
 * Ten passages on replication slots, enough to fill a search about them, and three each on two
 * other topics, whose first passage uses none of the everyday words a question would.
 */
export const PASSAGES: Passage[] = [
  ...page(
    "slots.html",
    "Replication Slots",
    [
      "Replication slots retain WAL for a standby until the standby has received it.",
      "How replication slots retain WAL: a slot records the position a standby still needs.",
      "When a standby is offline, its replication slots retain WAL on the primary.",
      "Physical replication slots retain WAL for a standby, and logical slots for a subscriber.",
      "Inactive replication slots retain WAL and can fill a disk when a standby is gone.",
      "Drop replication slots that retain WAL for a standby you no longer run.",
      "Replication slots retain WAL, and max_slot_wal_keep_size limits how much for a standby.",
      "Monitor replication slots to see how much WAL they retain for a standby.",
      "Replication slots also retain WAL for a base backup, and when a standby reconnects.",
      "Create replication slots for a standby before it starts, and they retain WAL at once.",
    ],
    1,
  ),
  ...page(
    "vacuum.html",
    "Automatic Vacuuming",
    [
      "autovacuum_vacuum_threshold sets the minimum number of updated or deleted tuples that trigger VACUUM.",
      "autovacuum_naptime sets the minimum delay between runs in any database.",
      "autovacuum_max_workers limits concurrent worker processes.",
    ],
    20,
  ),
  ...page(
    "parallel.html",
    "Parallel Plans",
    [
      "max_parallel_workers_per_gather caps workers started by one Gather node.",
      "min_parallel_table_scan_size sets smallest table considered for parallel scans.",
      "parallel_setup_cost estimates launching parallel worker processes.",
    ],
    30,
  ),
];

/**
 * Those passages as a searchable corpus behind pg's real Pool: embedded by the fake embedder and
 * ranked by their real cosine distance to each query. Everything else, the spend ledger included,
 * is fake-database's.
 */
export async function createFakeDocs(passages: Passage[] = PASSAGES) {
  const { vectors } = await createFakeEmbedder().embedder.embed(
    passages.map((p) => p.content),
    "document",
  );
  const { embedder, stats: embedding } = createFakeEmbedder("voyage-4");
  const { state, FakeConnection } = createFakeDatabase(embedder.model);
  /** Every retrieval statement, in order, with its bound values. */
  const reads: { sql: string; values: unknown[] }[] = [];

  const answer = (sql: string, values: unknown[]): object[] | null => {
    if (/embedding_model|embedding <=>|ts_rank_cd|doc_url AS/.test(sql))
      reads.push({ sql, values });
    if (sql.includes("embedding <=>")) {
      const query = JSON.parse(values[0] as string) as number[];
      return passages
        .map((p, i) => ({
          id: p.id,
          distance: 1 - vectors[i]!.reduce((sum, x, d) => sum + x * query[d]!, 0),
        }))
        .sort((a, b) => a.distance - b.distance || Number(a.id) - Number(b.id))
        .slice(0, values[2] as number);
    }
    if (sql.includes('doc_url AS "docUrl"'))
      return passages.filter((p) => (values[0] as string[]).includes(p.id));
    return null;
  };

  class DocsConnection extends FakeConnection {
    override query(...args: Parameters<InstanceType<typeof FakeConnection>["query"]>) {
      const [text, values = [], callback] = args;
      const rows = answer(text.replace(/\s+/g, " ").trim(), values) as Record<string, unknown>[];
      if (!rows) return super.query(...args);
      const result = { rows, rowCount: rows.length };
      if (callback) return void setImmediate(callback, null, result);
      return new Promise<typeof result>((resolve) => setImmediate(resolve, result));
    }
  }
  const Client = DocsConnection as unknown as new () => pg.ClientBase;
  // No idle timers left behind, so there's nothing to close.
  const pool = new pg.Pool({ max: 2, idleTimeoutMillis: 0, Client });
  return { pool, state, embedder, embedding, reads };
}
