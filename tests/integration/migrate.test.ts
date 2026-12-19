import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";

const MIGRATIONS_DIR = path.resolve("db/migrations");
let client: pg.Client;

beforeAll(async () => {
  client = new pg.Client({ connectionString: requireEnv("TEST_DATABASE_URL") });
  await client.connect();
  // This suite wipes the schema, so refuse to touch anything that isn't a *_test database.
  const { rows } = await client.query<{ db: string }>("SELECT current_database() AS db");
  const db = rows[0]?.db ?? "";
  if (!db.endsWith("_test")) throw new Error(`Refusing to wipe non-test database "${db}"`);
  await client.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
});

afterAll(async () => {
  await client?.end();
});

// The tests in this file run in order and share one database.
describe("runMigrations against a real database", () => {
  it("applies every migration to an empty database", async () => {
    expect(await runMigrations(client, MIGRATIONS_DIR)).toEqual([
      "0001_enable_pgvector.sql",
      "0002_chunks.sql",
      "0003_spend_ledger.sql",
      "0004_quota.sql",
      "0005_eval.sql",
      "0006_eval_judgment_inputs.sql",
      "0007_eval_final_attempts.sql",
    ]);
  });

  it("does nothing when run a second time", async () => {
    expect(await runMigrations(client, MIGRATIONS_DIR)).toEqual([]);
  });

  it("leaves pgvector usable", async () => {
    // Cosine distance between perpendicular vectors is 1.
    const { rows } = await client.query<{ distance: number }>(
      "SELECT '[1,0]'::vector <=> '[0,1]'::vector AS distance",
    );
    expect(rows[0]?.distance).toBeCloseTo(1);
  });
});
