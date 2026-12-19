import { existsSync } from "node:fs";
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import {
  parseDataset,
  serializeDataset,
  type DatasetLock,
  type EvalItem,
  type Fixture,
  type Problem,
} from "./dataset";

/** The committed evaluation files. Tests point `dir` somewhere else. */
export function evalPaths(dir = "eval") {
  return {
    dataset: path.join(dir, "dataset.jsonl"),
    fixtures: path.join(dir, "fixtures.json"),
    lock: path.join(dir, "dataset.lock.json"),
  };
}

export interface LoadedDataset {
  items: EvalItem[];
  parseProblems: Problem[];
  fixtures: Fixture[];
  lock: DatasetLock | null;
}

export async function loadDataset(dir = "eval"): Promise<LoadedDataset> {
  const paths = evalPaths(dir);
  const { items, problems } = parseDataset(await readFile(paths.dataset, "utf8"));
  const fixtures = existsSync(paths.fixtures)
    ? (JSON.parse(await readFile(paths.fixtures, "utf8")) as Fixture[])
    : [];
  const lock = existsSync(paths.lock)
    ? (JSON.parse(await readFile(paths.lock, "utf8")) as DatasetLock)
    : null;
  return { items, parseProblems: problems, fixtures, lock };
}

export async function saveDataset(items: EvalItem[], dir = "eval") {
  await writeFile(evalPaths(dir).dataset, serializeDataset(items));
}

export async function saveLock(lock: DatasetLock, dir = "eval") {
  await writeFile(evalPaths(dir).lock, JSON.stringify(lock, null, 2) + "\n");
}

export function printProblems(problems: Problem[]) {
  for (const p of problems) {
    const where = [p.id, p.line ? `line ${p.line}` : undefined].filter(Boolean).join(", ");
    console.log(
      `${p.severity === "error" ? "ERROR  " : "warning"} ${where ? `[${where}] ` : ""}${p.message}`,
    );
  }
}
