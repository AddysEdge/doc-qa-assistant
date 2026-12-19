import { createHash } from "node:crypto";
import { readdir, readFile } from "node:fs/promises";
import path from "node:path";
import type { ClientBase } from "pg";

export interface MigrationFile {
  version: string;
  name: string;
  filename: string;
  sql: string;
  checksum: string;
}

export interface AppliedMigration {
  version: string;
  checksum: string;
}

const FILENAME_PATTERN = /^(\d{4})_([a-z0-9_]+)\.sql$/;

// Any fixed number works; every migrator process must use the same one.
const ADVISORY_LOCK_ID = 7_351_001;

export function parseMigrationFilename(filename: string): { version: string; name: string } {
  const match = FILENAME_PATTERN.exec(filename);
  const version = match?.[1];
  const name = match?.[2];
  if (version === undefined || name === undefined) {
    throw new Error(`Bad migration filename "${filename}": expected NNNN_snake_case.sql`);
  }
  return { version, name };
}

export function checksum(sql: string): string {
  // Hash with LF line endings so a Windows checkout (CRLF) and Linux CI (LF) agree.
  return createHash("sha256").update(sql.replace(/\r\n/g, "\n")).digest("hex");
}

/**
 * Decides which migrations still need to run. It throws instead of guessing when the files on
 * disk no longer match what the database says was applied.
 */
export function planMigrations(
  files: MigrationFile[],
  applied: AppliedMigration[],
): MigrationFile[] {
  const byVersion = new Map<string, MigrationFile>();
  for (const file of files) {
    if (byVersion.has(file.version)) throw new Error(`Duplicate migration version ${file.version}`);
    byVersion.set(file.version, file);
  }

  for (const row of applied) {
    const file = byVersion.get(row.version);
    if (!file) {
      throw new Error(`Migration ${row.version} is in schema_migrations but its file is missing`);
    }
    if (file.checksum !== row.checksum) {
      throw new Error(
        `Migration ${file.filename} was edited after it was applied; add a new migration instead`,
      );
    }
  }

  const appliedVersions = new Set(applied.map((row) => row.version));
  return files
    .filter((file) => !appliedVersions.has(file.version))
    .sort((a, b) => a.version.localeCompare(b.version));
}

export async function loadMigrationFiles(dir: string): Promise<MigrationFile[]> {
  const filenames = (await readdir(dir)).filter((filename) => filename.endsWith(".sql"));
  return Promise.all(
    filenames.map(async (filename) => {
      const sql = await readFile(path.join(dir, filename), "utf8");
      return { ...parseMigrationFilename(filename), filename, sql, checksum: checksum(sql) };
    }),
  );
}

/** Applies pending migrations, each in its own transaction. Returns the filenames applied. */
export async function runMigrations(client: ClientBase, dir: string): Promise<string[]> {
  // Session-level lock: a second migrator waits here instead of applying the same files twice.
  await client.query("SELECT pg_advisory_lock($1)", [ADVISORY_LOCK_ID]);
  try {
    await client.query(`
      CREATE TABLE IF NOT EXISTS schema_migrations (
        version    text PRIMARY KEY,
        name       text NOT NULL,
        checksum   text NOT NULL,
        applied_at timestamptz NOT NULL DEFAULT now()
      )`);
    const { rows } = await client.query<AppliedMigration>(
      "SELECT version, checksum FROM schema_migrations",
    );
    const pending = planMigrations(await loadMigrationFiles(dir), rows);

    for (const migration of pending) {
      await client.query("BEGIN");
      try {
        await client.query(migration.sql);
        await client.query(
          "INSERT INTO schema_migrations (version, name, checksum) VALUES ($1, $2, $3)",
          [migration.version, migration.name, migration.checksum],
        );
        await client.query("COMMIT");
      } catch (err) {
        await client.query("ROLLBACK");
        throw new Error(`Migration ${migration.filename} failed`, { cause: err });
      }
    }
    return pending.map((migration) => migration.filename);
  } finally {
    await client.query("SELECT pg_advisory_unlock($1)", [ADVISORY_LOCK_ID]);
  }
}
