import { spawn } from "node:child_process";
import path from "node:path";
import { pathToFileURL } from "node:url";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { BudgetNotApprovedError, LedgerBudget } from "../../src/lib/cost/ledger";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { ingestPages } from "../../src/lib/ingest/ingest";
import { ingestionBudget } from "../../src/lib/ingest/run-budget";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";

// The fake embedder bills one token per character; this prices them like an embedding model.
const PRICED = { inputPerMTok: 0.06, outputPerMTok: 0 };
const pages = FIXTURE_PAGES.map(fixturePage);
let pool: pg.Pool;
let client: pg.PoolClient;

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 4 });
  client = await pool.connect();
  const { rows } = await client.query<{ db: string }>("SELECT current_database() AS db");
  const db = rows[0]?.db ?? "";
  if (!db.endsWith("_test")) throw new Error(`Refusing to wipe non-test database "${db}"`);
  await client.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
  await runMigrations(client, path.resolve("db/migrations"));
});

afterAll(async () => {
  client?.release();
  await pool?.end();
});

const ingest = (
  corpus: string,
  embedder: ReturnType<typeof createFakeEmbedder>["embedder"],
  guard: Parameters<typeof ingestPages>[0]["guard"],
) =>
  ingestPages({
    client,
    corpus,
    baseUrl: FIXTURE_BASE_URL,
    pages,
    embedder,
    pricing: PRICED,
    guard,
    maxBatchItems: 2, // several batches, so each one's ledger entry is checked
  });

// These tests share one database and run in order.
describe("ingestion spends from an approved ledger row", () => {
  it("refuses before any call when the row doesn't exist", async () => {
    await expect(ingestionBudget(pool, "never-approved", 1)).rejects.toBeInstanceOf(
      BudgetNotApprovedError,
    );
  });

  it("records every embedding batch against the row, at what the run's guard counted", async () => {
    await LedgerBudget.create(pool, "embed-test", 1);
    const { budget, guard, before } = await ingestionBudget(pool, "embed-test", 0.5);
    expect(before.spentUsd).toBe(0);
    const fake = createFakeEmbedder("fake-hash-v1");
    const report = await ingest("ledger", fake.embedder, budget);
    expect(report.stopped).toBeUndefined();
    expect(report.batches.length).toBeGreaterThan(1);

    const after = (await LedgerBudget.status(pool, "embed-test"))!;
    expect(after.settledCalls).toBe(report.batches.length);
    expect(after.settledCalls).toBe(fake.stats.calls);
    expect(after.openReservations).toBe(0);
    expect(after.reservedUsd).toBe(0);
    expect(after.spentUsd).toBeGreaterThan(0);
    expect(after.spentUsd).toBe(guard.spentUsd);
  });

  it("makes no call when the row can't cover the next batch", async () => {
    await LedgerBudget.create(pool, "embed-tiny", 0.000001);
    const { budget } = await ingestionBudget(pool, "embed-tiny", 1);
    const fake = createFakeEmbedder("fake-hash-v2"); // a new model, so everything needs embedding
    const report = await ingest("ledger-tiny", fake.embedder, budget);
    expect(report.stopped).toMatch(/"embed-tiny" exhausted/);
    expect(fake.stats.calls).toBe(0);
    const after = (await LedgerBudget.status(pool, "embed-tiny"))!;
    expect(after).toMatchObject({ spentUsd: 0, reservedUsd: 0, settledCalls: 0 });
  });

  it("keeps the run's own cap binding under a larger row", async () => {
    await LedgerBudget.create(pool, "embed-big", 1);
    const { budget } = await ingestionBudget(pool, "embed-big", 0.000001);
    const fake = createFakeEmbedder("fake-hash-v3");
    const report = await ingest("ledger-big", fake.embedder, budget);
    expect(report.stopped).toMatch(/^Budget exhausted/);
    expect(fake.stats.calls).toBe(0);
    const after = (await LedgerBudget.status(pool, "embed-big"))!;
    expect(after).toMatchObject({ spentUsd: 0, reservedUsd: 0, openReservations: 0 });
  });
});

describe("the ingest command", () => {
  it("refuses a real run without the ledger row it spends from, before reading anything", async () => {
    const repoRoot = path.resolve(".");
    const loader = pathToFileURL(path.join(repoRoot, "node_modules/tsx/dist/loader.mjs")).href;
    const { code, out } = await new Promise<{ code: number | null; out: string }>((resolve) => {
      const child = spawn(
        process.execPath,
        ["--import", loader, path.join(repoRoot, "scripts/ingest.ts"), "--yes", "--max-usd", "0.1"],
        {
          cwd: repoRoot,
          env: {
            PATH: process.env.PATH ?? "",
            SystemRoot: process.env.SystemRoot ?? "",
          } as unknown as NodeJS.ProcessEnv,
          stdio: ["ignore", "pipe", "pipe"],
        },
      );
      let text = "";
      child.stdout.on("data", (c: Buffer) => (text += c.toString()));
      child.stderr.on("data", (c: Buffer) => (text += c.toString()));
      child.on("close", (exit) => resolve({ code: exit, out: text }));
    });
    expect(code).not.toBe(0);
    expect(out).toContain("needs the approved ledger row it spends from");
  });
});
