import { REFUSAL_TEXT } from "../answer/refusal";
import { INLINE_CODE, parseAnswer, tokenizeInline } from "./markdown";
import { PG18_KEYWORDS } from "./pg18-keywords";

export type CitationFailure = "empty" | "unclosed_code_block" | "forged_ids" | "uncited_sentences";

/**
 * The result of checking an answer's citation *structure*. Passing means every prose sentence
 * points at a retrieved source; it does not mean the source supports the sentence. That is
 * judged separately (citation support, M4).
 */
export interface CitationCheck {
  ok: boolean;
  /** The answer is exactly REFUSAL_TEXT. */
  isRefusal: boolean;
  /** Retrieved ids the answer cites, in order of first use. */
  citedIds: string[];
  /** Distinct cited ids that weren't retrieved. */
  forgedIds: string[];
  /** Every id mention, valid or not, for the forged-id rate. */
  citationCount: number;
  forgedCount: number;
  /** Prose sentences and list items checked. */
  sentenceCount: number;
  /** Sentences with no valid citation. Raw model text: never send these to the browser. */
  uncitedSentences: string[];
  failures: CitationFailure[];
}

// A sentence ends at . ! or ? plus any closing quotes or brackets and any citations right after
// it ("…queries. [S1] Next"), followed by whitespace. The next sentence may start with any
// character, lowercase included, except "[S", which is a citation belonging to the sentence
// before it. A period after a common abbreviation ("e.g.", "i.e.", "etc.") doesn't end a sentence.
const SENTENCE_BREAK =
  /(?<=[.!?]["')\]]*(?:\s*\[S\d+(?:\s*,\s*S\d+)*\])*)(?<!\b(?:e\.g|i\.e|etc|vs|cf|approx|incl)\.)\s+(?!\[S\d)/i;

// Inline code is opaque while splitting: it's swapped for a placeholder with no punctuation, then
// put back, so "`SET x = 1. Then RESET x`" can't end a sentence in the middle.
const PLACEHOLDER = /\u0000(\d+)\u0000/g;

/**
 * How prose is split into sentences. The policy is part of an answer protocol's contract, and
 * its fingerprint (answer/protocol.ts), so a run records which one it used.
 * - sentences-1: the original splitter, unchanged. Every answer before answer-units-2 used it,
 *   and it stays the default everywhere.
 * - sentences-2: a candidate, used only by the opt-in answer-units-2 protocol. The same breaks,
 *   except one: a bare "..." standing for omitted SQL between two all-caps SQL keywords, as in
 *   "GENERATED ... AS IDENTITY" or "GRANT ... TO PUBLIC", doesn't end a sentence. Any other
 *   boundary still does, so a real second sentence after such a placeholder is still split off.
 *   Kept unchanged, with its own hand-made keyword list, so its fingerprint and replay stand.
 * - sentences-3: the next candidate, used only by answer-units-3. It joins across a bare "..."
 *   only with more evidence than a pair of words: the whole all-caps run before it (1-4 words) and
 *   the whole all-caps run after it (2-4 words) must consist of PostgreSQL 18 key words, from the
 *   official appendix (pg18-keywords.ts). Uppercase prose with any other word, a single uppercase
 *   word after the ellipsis, and long all-caps runs still split.
 */
export type SentencePolicy = "sentences-1" | "sentences-2" | "sentences-3";

// Words found around a placeholder in PostgreSQL's synopses. Case-sensitive: only all-caps words
// count, so prose such as "It waited... Then it failed." still splits as before.
const SQL_KEYWORDS = new Set(
  (
    "ADD ALL ALTER ALWAYS AND ANALYZE AS ASC BEGIN BETWEEN BY CASCADE CASE CHECK COLUMN COMMIT " +
    "CONCURRENTLY CONFLICT CONSTRAINT COPY CREATE CROSS CURRENT_USER DATABASE DEFAULT DEFERRABLE " +
    "DELETE DESC DISTINCT DO DOMAIN DROP EACH ELSE END EXCEPT EXECUTE EXISTS EXPLAIN EXTENSION " +
    "FILTER FOR FOREIGN FROM FULL FUNCTION GENERATED GRANT GROUP HAVING IDENTITY IF IN INCLUDE " +
    "INDEX INHERITS INNER INSERT INTERSECT INTO IS JOIN KEY LATERAL LEFT LIKE LIMIT LOCK MATERIALIZED " +
    "NOT NOTHING NULL NULLS OF OFFSET ON ONLY OR ORDER OUTER OVER OWNED OWNER PARTITION POLICY " +
    "PRIMARY PRIVILEGES PROCEDURE PUBLIC REFERENCES REFRESH RENAME REPLACE RESTRICT RETURNING " +
    "REVOKE RIGHT ROLE ROLLBACK ROW ROWS SCHEMA SELECT SEQUENCE SERVER SESSION SET STATEMENT " +
    "STORED TABLE TABLESPACE TEMPORARY THEN TO TRIGGER TRUNCATE TYPE UNION UNIQUE UPDATE USER " +
    "USING VACUUM VALUES VIEW WHEN WHERE WINDOW WITH"
  ).split(" "),
);

// The last word before a bare three-dot ellipsis that ends `before`, and the first word of `after`.
const WORD_BEFORE_ELLIPSIS = /(?:^|[^A-Za-z0-9_.])([A-Z][A-Z_]*)\s*\.\.\.$/;
const FIRST_WORD = /^([A-Z][A-Z_]*)(?![A-Za-z0-9_])/;

/** A break that sentences-2 keeps inside the sentence: "KEYWORD ... KEYWORD". */
function isSqlPlaceholder(before: string, after: string): boolean {
  const left = WORD_BEFORE_ELLIPSIS.exec(before)?.[1];
  const right = FIRST_WORD.exec(after)?.[1];
  return (
    left !== undefined && right !== undefined && SQL_KEYWORDS.has(left) && SQL_KEYWORDS.has(right)
  );
}

const SENTENCE_BREAK_ALL = new RegExp(SENTENCE_BREAK.source, "gi");

/** sentences-1's breaks, minus the ones `keep` keeps inside the sentence. */
function splitKeeping(masked: string, keep: (before: string, after: string) => boolean): string[] {
  const pieces: string[] = [];
  let start = 0;
  for (const match of masked.matchAll(SENTENCE_BREAK_ALL)) {
    const end = match.index + match[0].length;
    if (keep(masked.slice(0, match.index), masked.slice(end))) continue;
    pieces.push(masked.slice(start, match.index));
    start = end;
  }
  pieces.push(masked.slice(start));
  return pieces;
}

const PG_KEYWORDS = new Set(PG18_KEYWORDS.map(([word]) => word));
const CAPS_WORD = /^[A-Z][A-Z0-9_]*$/;
const MAX_RUN = 4;

/**
 * sentences-3: a break right after a bare "..." stays inside the sentence only when the all-caps
 * run before it (1-4 words) and the run after it (2-4 words) are made entirely of PostgreSQL 18
 * key words. A run ends at anything that isn't a bare all-caps word; the run after may end with
 * the last word's own punctuation ("PARTITION OF, giving…"). Inline code is already masked.
 */
function isPgPlaceholder(before: string, after: string): boolean {
  if (!/(?<!\.)\.\.\.$/.test(before)) return false;
  const left = before.slice(0, -3).replace(/ $/, "").split(" ");
  const leftRun: string[] = [];
  for (let i = left.length - 1; i >= 0 && CAPS_WORD.test(left[i]!); i--) leftRun.unshift(left[i]!);
  const rightRun: string[] = [];
  for (const token of after.split(" ")) {
    const word = token.replace(/[.,;:!?)]+$/, "");
    if (!CAPS_WORD.test(word)) break;
    rightRun.push(word);
    if (word !== token) break; // punctuation ends the run
  }
  const allKeywords = (run: string[]) => run.every((w) => PG_KEYWORDS.has(w));
  return (
    leftRun.length >= 1 &&
    leftRun.length <= MAX_RUN &&
    rightRun.length >= 2 &&
    rightRun.length <= MAX_RUN &&
    allKeywords(leftRun) &&
    allKeywords(rightRun)
  );
}

export function splitSentences(text: string, policy: SentencePolicy = "sentences-1"): string[] {
  const spans: string[] = [];
  const masked = text.replace(INLINE_CODE, (span) => `\u0000${spans.push(span) - 1}\u0000`);
  // sentences-1 is the original call, untouched, so historical runs split exactly as they did.
  const pieces =
    policy === "sentences-1"
      ? masked.split(SENTENCE_BREAK)
      : splitKeeping(masked, policy === "sentences-2" ? isSqlPlaceholder : isPgPlaceholder);
  return pieces
    .map((s) => s.replace(PLACEHOLDER, (_, i: string) => spans[Number(i)]!).trim())
    .filter((s) => s !== "");
}

/** Citation ids in prose. Brackets inside inline code are code, not citations. */
function idsIn(text: string): string[] {
  return tokenizeInline(text).flatMap((t) => (t.kind === "citation" ? t.ids : []));
}

// A unit that is only citations (e.g. a stray "[S2]") makes no claim of its own.
const hasWords = (text: string) =>
  tokenizeInline(text).some((t) => t.kind !== "citation" && /[\p{L}\p{N}]/u.test(t.text));

/** Prose sentences and list items (code blocks excluded), the units the check works on. */
function proseUnits(
  blocks: ReturnType<typeof parseAnswer>["blocks"],
  policy: SentencePolicy,
): string[] {
  return blocks
    .flatMap((block) =>
      block.kind === "code" ? [] : block.kind === "list" ? block.items : [block.text],
    )
    .flatMap((text) => splitSentences(text, policy))
    .filter(hasWords);
}

/** Each prose sentence with the source ids it cites, split exactly as checkCitations splits. */
export function citedSentences(
  answer: string,
  policy: SentencePolicy = "sentences-1",
): { text: string; ids: string[] }[] {
  return proseUnits(parseAnswer(answer.trim()).blocks, policy).map((text) => ({
    text,
    ids: idsIn(text),
  }));
}

/**
 * Checks that every prose sentence and list item cites at least one retrieved source and that
 * no cited id is made up. Fenced code blocks and inline code are exempt, and so is the refusal
 * sentence. Headings count as prose; the prompt asks for none.
 */
export function checkCitations(
  answer: string,
  retrievedIds: readonly string[],
  policy: SentencePolicy = "sentences-1",
): CitationCheck {
  const trimmed = answer.trim();
  const isRefusalAnswer = trimmed === REFUSAL_TEXT;
  const parsed = parseAnswer(trimmed);
  const retrieved = new Set(retrievedIds);

  const units = proseUnits(parsed.blocks, policy);
  const claims = units.filter((u) => u !== REFUSAL_TEXT);

  const mentions = units.flatMap(idsIn);
  const citedIds = [...new Set(mentions.filter((id) => retrieved.has(id)))];
  const forgedIds = [...new Set(mentions.filter((id) => !retrieved.has(id)))];
  const uncitedSentences = claims.filter((u) => !idsIn(u).some((id) => retrieved.has(id)));

  const failures: CitationFailure[] = [];
  if (!isRefusalAnswer && claims.length === 0) failures.push("empty");
  if (parsed.unclosedFence) failures.push("unclosed_code_block");
  if (forgedIds.length > 0) failures.push("forged_ids");
  if (uncitedSentences.length > 0) failures.push("uncited_sentences");

  return {
    ok: failures.length === 0,
    isRefusal: isRefusalAnswer,
    citedIds,
    forgedIds,
    citationCount: mentions.length,
    forgedCount: mentions.filter((id) => !retrieved.has(id)).length,
    sentenceCount: units.length,
    uncitedSentences,
    failures,
  };
}
