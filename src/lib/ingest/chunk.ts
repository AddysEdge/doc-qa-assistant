import { countTokens, decode, encode } from "gpt-tokenizer/encoding/o200k_base";
import type { Block, Section } from "./parse";

export interface ChunkOptions {
  maxTokens: number;
  overlapRatio: number;
}

export const DEFAULT_CHUNK_OPTIONS: ChunkOptions = { maxTokens: 800, overlapRatio: 0.15 };

export interface Chunk {
  page: string;
  anchor: string;
  title: string;
  headingPath: string[];
  /** The heading line, e.g. "Index Types > B-Tree". */
  context: string;
  content: string;
  /** o200k tokens in embeddingText(chunk). */
  tokenCount: number;
}

/** The exact string sent to the embedder: the heading line, a blank line, then the content. */
export function embeddingText(chunk: Pick<Chunk, "context" | "content">): string {
  return `${chunk.context}\n\n${chunk.content}`;
}

/** The smallest piece the chunker moves around: a sentence, a table row or part of a code block. */
interface Unit {
  text: string;
  /** What goes between this unit and the one before it. */
  separator: "\n\n" | "\n" | " " | "";
  /** Token count, plus 1 for the separator. Slightly high on purpose. */
  tokens: number;
}

const FENCE_OPEN = "```\n";
const FENCE_CLOSE = "\n```";

function unit(text: string, separator: Unit["separator"]): Unit {
  return { text, separator, tokens: countTokens(text) + 1 };
}

function joinUnits(units: Unit[]): string {
  return units.map((u, i) => (i === 0 ? "" : u.separator) + u.text).join("");
}

/** Last resort for a single piece that is too long: cut it every `budget` tokens. */
function hardSplit(text: string, budget: number): string[] {
  const tokens = encode(text);
  const pieces: string[] = [];
  for (let i = 0; i < tokens.length; i += budget) pieces.push(decode(tokens.slice(i, i + budget)));
  return pieces;
}

// A sentence ends at . ! or ? followed by whitespace and a capital, digit or quote,
// so "e.g. the" and "pg_stat_activity.state" stay together.
function splitSentences(text: string): string[] {
  return text.split(/(?<=[.!?])\s+(?=[A-Z0-9"'(`])/);
}

/** Breaks a block into units that each fit within `budget` tokens. */
function toUnits(block: Block, budget: number): Unit[] {
  const pieceBudget = budget - 2;
  if (block.kind === "code") {
    const codeBudget = pieceBudget - countTokens(FENCE_OPEN + FENCE_CLOSE);
    const pieces: string[] = [];
    let current: string[] = [];
    for (const line of block.text.split("\n")) {
      const lines = countTokens(line) > codeBudget ? hardSplit(line, codeBudget) : [line];
      for (const piece of lines) {
        if (current.length > 0 && countTokens([...current, piece].join("\n")) > codeBudget) {
          pieces.push(current.join("\n"));
          current = [];
        }
        current.push(piece);
      }
    }
    if (current.length > 0) pieces.push(current.join("\n"));
    return pieces.map((piece) => unit(FENCE_OPEN + piece + FENCE_CLOSE, "\n\n"));
  }

  // Table text has one row per line; prose is split into sentences.
  const isTable = block.text.includes("\n");
  const parts = isTable ? block.text.split("\n") : splitSentences(block.text);
  const units: Unit[] = [];
  parts.forEach((part, i) => {
    const separator = i === 0 ? "\n\n" : isTable ? "\n" : " ";
    const pieces = countTokens(part) > pieceBudget ? hardSplit(part, pieceBudget) : [part];
    pieces.forEach((piece, j) => units.push(unit(piece, j === 0 ? separator : "")));
  });
  return units;
}

/** The trailing units of a chunk, up to `ratio` of its tokens, to repeat at the start of the next. */
function overlapTail(units: Unit[], ratio: number): Unit[] {
  const limit = ratio * units.reduce((sum, u) => sum + u.tokens, 0);
  const tail: Unit[] = [];
  let total = 0;
  // i > 0: never carry the whole chunk over.
  for (let i = units.length - 1; i > 0; i--) {
    const u = units[i]!;
    if (total + u.tokens > limit) break;
    total += u.tokens;
    tail.unshift(u);
  }
  return tail;
}

/** Greedily fills chunks up to `budget` tokens, repeating ~`overlapRatio` of each at the next. */
function packUnits(units: Unit[], budget: number, overlapRatio: number): Unit[][] {
  const groups: Unit[][] = [];
  let current: Unit[] = [];
  let currentTokens = 0;
  for (const u of units) {
    if (current.length > 0 && currentTokens + u.tokens > budget) {
      groups.push(current);
      current = overlapTail(current, overlapRatio);
      currentTokens = current.reduce((sum, c) => sum + c.tokens, 0);
      if (currentTokens + u.tokens > budget) {
        current = [];
        currentTokens = 0;
      }
    }
    current.push(u);
    currentTokens += u.tokens;
  }
  if (current.length > 0) groups.push(current);
  return groups;
}

/** Splits one section into chunks of at most `maxTokens`. Chunks never span two sections. */
export function chunkSection(section: Section, options = DEFAULT_CHUNK_OPTIONS): Chunk[] {
  const context = section.headingPath.join(" > ");
  const budget = options.maxTokens - countTokens(`${context}\n\n`);
  if (budget < 50) throw new Error(`${section.page}#${section.anchor}: heading leaves no room`);

  const units = section.blocks.flatMap((block) => toUnits(block, budget));
  return packUnits(units, budget, options.overlapRatio).map((group) => {
    const content = joinUnits(group);
    const tokenCount = countTokens(embeddingText({ context, content }));
    if (tokenCount > options.maxTokens) {
      throw new Error(`${section.page}#${section.anchor}: chunk has ${tokenCount} tokens`);
    }
    const { page, anchor, title, headingPath } = section;
    return { page, anchor, title, headingPath, context, content, tokenCount };
  });
}
