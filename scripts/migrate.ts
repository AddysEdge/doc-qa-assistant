import path from "node:path";
import pg from "pg";
import { runMigrations } from "../src/lib/db/migrate";
import { loadDotEnv, requireEnv } from "../src/lib/env";

loadDotEnv();
const client = new pg.Client({ connectionString: requireEnv("DATABASE_URL") });
await client.connect();
try {
  const applied = await runMigrations(client, path.resolve("db/migrations"));
  console.log(applied.length > 0 ? `Applied: ${applied.join(", ")}` : "Database is up to date.");
} finally {
  await client.end();
}
