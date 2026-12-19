import { describe, expect, it } from "vitest";
import {
  checksum,
  parseMigrationFilename,
  planMigrations,
  type MigrationFile,
} from "../../src/lib/db/migrate";

function file(filename: string, sql = "SELECT 1;"): MigrationFile {
  return { ...parseMigrationFilename(filename), filename, sql, checksum: checksum(sql) };
}

describe("parseMigrationFilename", () => {
  it("reads the version and name", () => {
    expect(parseMigrationFilename("0001_enable_pgvector.sql")).toEqual({
      version: "0001",
      name: "enable_pgvector",
    });
  });

  it.each(["init.sql", "1_init.sql", "0001-init.sql", "0001_Init.sql", "0001_init.txt"])(
    "rejects %s",
    (filename) => {
      expect(() => parseMigrationFilename(filename)).toThrow(/NNNN_snake_case/);
    },
  );
});

describe("checksum", () => {
  it("is the same for CRLF and LF line endings", () => {
    expect(checksum("SELECT 1;\r\nSELECT 2;\r\n")).toBe(checksum("SELECT 1;\nSELECT 2;\n"));
  });

  it("changes when the SQL changes", () => {
    expect(checksum("SELECT 1;")).not.toBe(checksum("SELECT 2;"));
  });
});

describe("planMigrations", () => {
  it("returns unapplied migrations in version order", () => {
    const files = [file("0003_c.sql"), file("0001_a.sql"), file("0002_b.sql")];
    const applied = [{ version: "0001", checksum: checksum("SELECT 1;") }];
    expect(planMigrations(files, applied).map((m) => m.filename)).toEqual([
      "0002_b.sql",
      "0003_c.sql",
    ]);
  });

  it("returns nothing when every migration is applied", () => {
    const applied = [{ version: "0001", checksum: checksum("SELECT 1;") }];
    expect(planMigrations([file("0001_a.sql")], applied)).toEqual([]);
  });

  it("rejects an applied migration whose file was edited", () => {
    const applied = [{ version: "0001", checksum: checksum("SELECT 1;") }];
    expect(() => planMigrations([file("0001_a.sql", "SELECT 42;")], applied)).toThrow(
      /edited after it was applied/,
    );
  });

  it("rejects an applied migration whose file is missing", () => {
    const applied = [{ version: "0001", checksum: checksum("SELECT 1;") }];
    expect(() => planMigrations([file("0002_b.sql")], applied)).toThrow(/file is missing/);
  });

  it("rejects two files with the same version", () => {
    expect(() => planMigrations([file("0001_a.sql"), file("0001_b.sql")], [])).toThrow(
      /Duplicate migration version 0001/,
    );
  });
});
