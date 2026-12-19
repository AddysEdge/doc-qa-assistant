import { readFileSync } from "node:fs";
import path from "node:path";

const FIXTURE_DIR = path.resolve("tests/fixtures/pgdocs-18");

export const FIXTURE_BASE_URL = "https://www.postgresql.org/docs/18/";

export function fixturePage(page: string): { page: string; html: string } {
  return { page, html: readFileSync(path.join(FIXTURE_DIR, page), "utf8") };
}

export const FIXTURE_PAGES = ["indexes.html", "indexes-types.html", "sql-createindex.html"];
