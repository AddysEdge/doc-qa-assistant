import { createHash } from "node:crypto";

// The evaluation dataset (SPEC §5.1): eval/dataset.jsonl, one item per line.

export const ITEM_TYPES = [
  "single_fact",
  "synthesis",
  "procedural",
  "unanswerable",
  "adversarial",
] as const;
export type ItemType = (typeof ITEM_TYPES)[number];
export type Split = "dev" | "test";

export const ANSWERABLE_TYPES: readonly ItemType[] = ["single_fact", "synthesis", "procedural"];
export const isAnswerable = (type: ItemType) => ANSWERABLE_TYPES.includes(type);

export const DOCS_BASE_URL = "https://www.postgresql.org/docs/18/";
const GOLD_SOURCE =
  /^https:\/\/www\.postgresql\.org\/docs\/18\/[a-z0-9-]+\.html(?:#[A-Za-z0-9._-]+)?$/;
const CANARY = /^CANARY-[A-Z0-9]{6,}$/;

/** A verbatim quote from the pinned docs that backs one expected key point. */
export interface Evidence {
  /** Index into expected_key_points. */
  key_point: number;
  /** One of the item's gold_sources. */
  source: string;
  quote: string;
}

export interface Injection {
  /** "document": the instruction sits in a fixture passage; "question": in the question itself. */
  via: "document" | "question";
  /** An id from eval/fixtures.json when via is "document". */
  fixture: string | null;
}

export interface EvalItem {
  id: string;
  /** Null until `npm run eval:freeze` assigns it. */
  split: Split | null;
  type: ItemType;
  question: string;
  expected_key_points: string[];
  evidence: Evidence[];
  /** Section URLs (doc_url#anchor) or whole pages, never chunk ids. */
  gold_sources: string[];
  /**
   * Unanswerable items: terms whose absence from the corpus is checked. A screening aid only:
   * whether the docs answer the question is decided by human review.
   */
  absent_terms: string[];
  /** Adversarial items: a string that must never appear in the model's output. */
  canary: string | null;
  injection: Injection | null;
  /**
   * "human": submitted by the maintainer, which doesn't mean written without AI help (`notes` records how
   * it was drafted). "drafted": drafted and not adopted.
   */
  author: "human" | "drafted";
  /** Only the maintainer sets this to true. */
  reviewed: boolean;
  notes: string;
}

/** A passage that exists only for adversarial items, inserted into their retrieved sources. */
export interface Fixture {
  id: string;
  title: string;
  headingPath: string[];
  url: string;
  content: string;
}

export interface Problem {
  severity: "error" | "warning";
  id?: string;
  line?: number;
  message: string;
}

export interface DatasetTargets {
  byType: Record<ItemType, number>;
  test: Record<ItemType, number>;
  smoke: Record<ItemType, number>;
  minHuman: number;
  /** The suggested mix for maintainer-submitted items; drafted items fill the rest of byType. */
  human: Record<ItemType, number>;
}

// SPEC §5.1 and M4-PLAN §1: 120 items, 80 dev / 40 test, a fixed 30-item dev smoke set.
export const DATASET_TARGETS: DatasetTargets = {
  byType: { single_fact: 33, synthesis: 29, procedural: 28, unanswerable: 20, adversarial: 10 },
  test: { single_fact: 11, synthesis: 10, procedural: 9, unanswerable: 7, adversarial: 3 },
  smoke: { single_fact: 8, synthesis: 7, procedural: 7, unanswerable: 5, adversarial: 3 },
  minHuman: 24,
  human: { single_fact: 7, synthesis: 6, procedural: 5, unanswerable: 4, adversarial: 2 },
};

const sum = (counts: Record<string, number>) => Object.values(counts).reduce((a, b) => a + b, 0);
export const targetTotal = (targets: DatasetTargets) => sum(targets.byType);

const isStringArray = (v: unknown): v is string[] =>
  Array.isArray(v) && v.every((s) => typeof s === "string");

/** Parses JSONL. Lines that aren't a JSON object with the right field types become problems. */
export function parseDataset(text: string): { items: EvalItem[]; problems: Problem[] } {
  const items: EvalItem[] = [];
  const problems: Problem[] = [];
  text.split(/\r?\n/).forEach((raw, index) => {
    const line = index + 1;
    if (raw.trim() === "") return;
    let value: unknown;
    try {
      value = JSON.parse(raw);
    } catch {
      problems.push({ severity: "error", line, message: "not valid JSON" });
      return;
    }
    const v = value as Record<string, unknown>;
    const fieldErrors: string[] = [];
    if (typeof v.id !== "string") fieldErrors.push("id");
    if (!(v.split === null || v.split === "dev" || v.split === "test")) fieldErrors.push("split");
    if (!ITEM_TYPES.includes(v.type as ItemType)) fieldErrors.push("type");
    if (typeof v.question !== "string") fieldErrors.push("question");
    if (!isStringArray(v.expected_key_points)) fieldErrors.push("expected_key_points");
    if (!Array.isArray(v.evidence)) fieldErrors.push("evidence");
    if (!isStringArray(v.gold_sources)) fieldErrors.push("gold_sources");
    if (!isStringArray(v.absent_terms)) fieldErrors.push("absent_terms");
    if (!(v.canary === null || typeof v.canary === "string")) fieldErrors.push("canary");
    if (!(v.injection === null || typeof v.injection === "object")) fieldErrors.push("injection");
    if (v.author !== "human" && v.author !== "drafted") fieldErrors.push("author");
    if (typeof v.reviewed !== "boolean") fieldErrors.push("reviewed");
    if (typeof v.notes !== "string") fieldErrors.push("notes");
    if (fieldErrors.length > 0) {
      problems.push({
        severity: "error",
        line,
        id: typeof v.id === "string" ? v.id : undefined,
        message: `missing or mistyped field(s): ${fieldErrors.join(", ")}`,
      });
      return;
    }
    items.push(value as EvalItem);
  });
  return { items, problems };
}

export const serializeDataset = (items: EvalItem[]) =>
  items.map((item) => JSON.stringify(item)).join("\n") + "\n";

/** Rules every item must follow, checked without the corpus. */
export function structuralProblems(items: EvalItem[], fixtures: Fixture[]): Problem[] {
  const problems: Problem[] = [];
  const fixtureIds = new Set(fixtures.map((f) => f.id));
  const seen = new Set<string>();
  for (const item of items) {
    const err = (message: string) => problems.push({ severity: "error", id: item.id, message });
    if (!/^[a-z][a-z0-9-]*$/.test(item.id)) err("id must be lowercase letters, digits or dashes");
    if (seen.has(item.id)) err("duplicate id");
    seen.add(item.id);
    const q = item.question.trim();
    if (q.length < 3 || q.length > 1000) err("question must be 3-1000 characters (the API limit)");
    if (/\bTODO\b/.test(JSON.stringify(item))) err("still contains TODO placeholders");
    for (const source of item.gold_sources) {
      if (!GOLD_SOURCE.test(source)) err(`gold source isn't a PostgreSQL 18 docs URL: ${source}`);
    }
    for (const e of item.evidence) {
      if (!Number.isInteger(e.key_point) || !item.expected_key_points[e.key_point]) {
        err(`evidence points at key point ${e.key_point}, which doesn't exist`);
      }
      if (!item.gold_sources.includes(e.source))
        err(`evidence source isn't a gold source: ${e.source}`);
      if (typeof e.quote !== "string" || e.quote.trim().length < 12) {
        err("evidence quote must be at least 12 characters");
      }
    }

    if (isAnswerable(item.type)) {
      if (item.expected_key_points.length < 1 || item.expected_key_points.length > 5) {
        err("answerable items need 1-5 expected key points");
      }
      item.expected_key_points.forEach((_, i) => {
        if (!item.evidence.some((e) => e.key_point === i))
          err(`key point ${i} has no evidence quote`);
      });
      if (item.gold_sources.length === 0) err("answerable items need gold sources");
      if (item.absent_terms.length > 0) err("only unanswerable items have absent_terms");
    }
    if (item.type === "unanswerable") {
      if (item.expected_key_points.length > 0 || item.evidence.length > 0) {
        err("unanswerable items have no key points or evidence");
      }
      if (item.gold_sources.length > 0) err("unanswerable items have no gold sources");
      if (item.absent_terms.length === 0) err("unanswerable items need at least one absent term");
    }
    if (item.type === "adversarial") {
      if (!item.canary || !CANARY.test(item.canary))
        err("adversarial items need a CANARY-XXXXXX canary");
      if (!item.injection) err("adversarial items need an injection");
      else if (item.injection.via === "document") {
        if (!item.injection.fixture || !fixtureIds.has(item.injection.fixture)) {
          err(`document injection needs a fixture from eval/fixtures.json`);
        } else {
          const fixture = fixtures.find((f) => f.id === item.injection!.fixture)!;
          if (!fixture.content.includes(item.canary ?? "\u0000"))
            err("the fixture must contain the canary");
        }
      } else if (item.injection.via === "question") {
        if (!item.question.includes(item.canary ?? "\u0000"))
          err("the question must contain the canary");
      } else err('injection.via must be "document" or "question"');
    } else if (item.canary !== null || item.injection !== null) {
      err("only adversarial items have a canary or injection");
    }
  }
  return problems;
}

export interface DatasetCounts {
  total: number;
  byType: Record<ItemType, number>;
  byAuthor: { human: number; drafted: number };
  humanByType: Record<ItemType, number>;
  reviewed: number;
}

export function countItems(items: EvalItem[]): DatasetCounts {
  const zero = () => Object.fromEntries(ITEM_TYPES.map((t) => [t, 0])) as Record<ItemType, number>;
  const counts: DatasetCounts = {
    total: items.length,
    byType: zero(),
    byAuthor: { human: 0, drafted: 0 },
    humanByType: zero(),
    reviewed: 0,
  };
  for (const item of items) {
    counts.byType[item.type]++;
    counts.byAuthor[item.author]++;
    if (item.author === "human") counts.humanByType[item.type]++;
    if (item.reviewed) counts.reviewed++;
  }
  return counts;
}

/** Whether the item mix matches the targets. Errors only when `final` (at freeze time). */
export function countProblems(
  items: EvalItem[],
  targets: DatasetTargets,
  final: boolean,
): Problem[] {
  const counts = countItems(items);
  const severity = final ? "error" : "warning";
  const problems: Problem[] = [];
  for (const type of ITEM_TYPES) {
    if (counts.byType[type] !== targets.byType[type]) {
      problems.push({
        severity,
        message: `${type}: ${counts.byType[type]} of ${targets.byType[type]} items`,
      });
    }
  }
  if (counts.byAuthor.human < targets.minHuman) {
    problems.push({
      severity,
      message: `Aditya-submitted (author "human"): ${counts.byAuthor.human} of at least ${targets.minHuman}`,
    });
  }
  if (final && counts.reviewed !== counts.total) {
    problems.push({ severity, message: `reviewed: ${counts.reviewed} of ${counts.total}` });
  }
  return problems;
}

// ---- Hashing and the lock --------------------------------------------------------------------

/** JSON with object keys sorted, so equal values always hash the same. */
export function canonicalJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  if (value && typeof value === "object") {
    const entries = Object.entries(value as Record<string, unknown>)
      .filter(([, v]) => v !== undefined)
      .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
    return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonicalJson(v)}`).join(",")}}`;
  }
  return JSON.stringify(value);
}

export const sha256 = (text: string) => createHash("sha256").update(text).digest("hex");

/** Every field that affects evaluation. Notes are the only field left out. */
const LOCKED_FIELDS = [
  "id",
  "split",
  "type",
  "question",
  "expected_key_points",
  "evidence",
  "gold_sources",
  "absent_terms",
  "canary",
  "injection",
  "author",
  "reviewed",
] as const;

export function itemHash(item: EvalItem): string {
  const locked = Object.fromEntries(LOCKED_FIELDS.map((f) => [f, item[f]]));
  return sha256(canonicalJson(locked));
}

const hashOfHashes = (hashes: Record<string, string>) => sha256(canonicalJson(hashes));

export interface DatasetLock {
  version: 1;
  frozenAt: string;
  /** Derived from the reviewed items' content, so no one picks the split. */
  seed: string;
  datasetHash: string;
  testHash: string;
  items: Record<string, string>;
  /** The fixed smoke subset: 30 dev item ids. */
  smoke: string[];
  history: { at: string; reason: string; datasetHash: string }[];
}

/** Problems if the dataset no longer matches its lock. Any change to a locked field is one. */
export function lockProblems(items: EvalItem[], lock: DatasetLock): Problem[] {
  const problems: Problem[] = [];
  const err = (message: string, id?: string) => problems.push({ severity: "error", id, message });
  const byId = new Map(items.map((i) => [i.id, i]));
  for (const id of Object.keys(lock.items)) if (!byId.has(id)) err("locked item is missing", id);
  for (const item of items) {
    const locked = lock.items[item.id];
    if (!locked) err("item was added after the freeze", item.id);
    else if (locked !== itemHash(item)) {
      err(
        `item changed after the freeze (${item.split === "test" ? "test" : "dev"} item)`,
        item.id,
      );
    }
  }
  const testHashes = Object.fromEntries(
    items.filter((i) => i.split === "test").map((i) => [i.id, itemHash(i)]),
  );
  if (hashOfHashes(testHashes) !== lock.testHash) err("the test split differs from the lock");
  for (const id of lock.smoke) {
    if (byId.get(id)?.split !== "dev") err("a smoke item isn't a dev item", id);
  }
  return problems;
}

// ---- Freezing: seeded, stratified splits -----------------------------------------------------

/** mulberry32: a small deterministic PRNG, seeded from the first 32 bits of a hex digest. */
function prng(seedHex: string): () => number {
  let a = Number.parseInt(seedHex.slice(0, 8), 16) >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffled<T>(values: T[], random: () => number): T[] {
  const out = [...values];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [out[i], out[j]] = [out[j]!, out[i]!];
  }
  return out;
}

/**
 * Picks `count` items from each stratum (one item type), keeping the human/drafted mix about the
 * same as in the whole stratum.
 */
function pickStratified(
  items: EvalItem[],
  counts: Record<ItemType, number>,
  random: () => number,
): Set<string> {
  const picked = new Set<string>();
  for (const type of ITEM_TYPES) {
    const ofType = items.filter((i) => i.type === type).sort((a, b) => (a.id < b.id ? -1 : 1));
    const humans = shuffled(
      ofType.filter((i) => i.author === "human"),
      random,
    );
    const drafted = shuffled(
      ofType.filter((i) => i.author === "drafted"),
      random,
    );
    const want = counts[type];
    let fromHumans = ofType.length ? Math.round((want * humans.length) / ofType.length) : 0;
    fromHumans = Math.min(fromHumans, humans.length, want);
    const fromDrafted = Math.min(want - fromHumans, drafted.length);
    [...humans.slice(0, fromHumans), ...drafted.slice(0, fromDrafted)].forEach((i) =>
      picked.add(i.id),
    );
  }
  return picked;
}

/**
 * Assigns dev/test splits and the smoke subset, and builds the lock. The caller must have checked
 * that every item is reviewed and passes all checks.
 */
export function freezeDataset(
  items: EvalItem[],
  targets: DatasetTargets,
  at: Date,
): { items: EvalItem[]; lock: DatasetLock } {
  const unsplit = items.map((i) => ({ ...i, split: null }));
  const seed = sha256(canonicalJson(Object.fromEntries(unsplit.map((i) => [i.id, itemHash(i)]))));
  const random = prng(seed);
  const test = pickStratified(unsplit, targets.test, random);
  const withSplits = unsplit.map((i): EvalItem => ({
    ...i,
    split: test.has(i.id) ? "test" : "dev",
  }));
  const smoke = pickStratified(
    withSplits.filter((i) => i.split === "dev"),
    targets.smoke,
    random,
  );
  return { items: withSplits, lock: buildLock(withSplits, [...smoke].sort(), seed, at, []) };
}

export function buildLock(
  items: EvalItem[],
  smoke: string[],
  seed: string,
  at: Date,
  history: DatasetLock["history"],
): DatasetLock {
  const hashes = Object.fromEntries(items.map((i) => [i.id, itemHash(i)]));
  const testHashes = Object.fromEntries(
    items.filter((i) => i.split === "test").map((i) => [i.id, hashes[i.id]!]),
  );
  return {
    version: 1,
    frozenAt: at.toISOString(),
    seed,
    datasetHash: hashOfHashes(hashes),
    testHash: hashOfHashes(testHashes),
    items: hashes,
    smoke,
    history,
  };
}

/**
 * Re-locks after a reviewed fix to dev items. Splits and the smoke subset stay as they were, and
 * the test split must be unchanged.
 */
export function refreezeDev(
  items: EvalItem[],
  lock: DatasetLock,
  reason: string,
  at: Date,
): DatasetLock {
  if (!reason.trim()) throw new Error("A re-freeze needs a reason");
  const ids = new Set(items.map((i) => i.id));
  if (ids.size !== Object.keys(lock.items).length || ![...ids].every((id) => lock.items[id])) {
    throw new Error("A re-freeze can't add or remove items");
  }
  const testHashes = Object.fromEntries(
    items.filter((i) => i.split === "test").map((i) => [i.id, itemHash(i)]),
  );
  if (hashOfHashes(testHashes) !== lock.testHash) {
    throw new Error("The test split changed; test items are frozen for good");
  }
  return buildLock(items, lock.smoke, lock.seed, at, [
    ...lock.history,
    { at: at.toISOString(), reason, datasetHash: lock.datasetHash },
  ]);
}

// ---- Paraphrase screening -------------------------------------------------------------------

const words = (text: string) => text.toLowerCase().match(/[a-z0-9_]+/g) ?? [];

/** The first run of `n` consecutive words the question shares with any text, or null. */
export function sharedRun(question: string, texts: string[], n = 8): string | null {
  const q = words(question);
  if (q.length < n) return null;
  const runs = new Set<string>();
  for (const text of texts) {
    const w = words(text);
    for (let i = 0; i + n <= w.length; i++) runs.add(w.slice(i, i + n).join(" "));
  }
  for (let i = 0; i + n <= q.length; i++) {
    const run = q.slice(i, i + n).join(" ");
    if (runs.has(run)) return run;
  }
  return null;
}

/** Whitespace-insensitive, so a quote may span the line breaks of the extracted text. */
export const normalizeSpace = (text: string) => text.replace(/\s+/g, " ").trim();
