/**
 * The Markdown subset answers may use. The citation validator and the UI both parse answers with
 * this one function, so they always agree on what counts as prose and what counts as code.
 */
export type AnswerBlock =
  | { kind: "paragraph"; text: string }
  | { kind: "heading"; text: string }
  | { kind: "list"; ordered: boolean; items: string[] }
  | { kind: "code"; text: string };

export interface ParsedAnswer {
  blocks: AnswerBlock[];
  /** A ``` fence that was opened but never closed. */
  unclosedFence: boolean;
}

export type InlineToken =
  | { kind: "text"; text: string }
  | { kind: "code"; text: string }
  | { kind: "citation"; ids: string[] };

// Inline code is matched first: anything between backticks renders as code, so it can't be a
// citation or end a sentence.
export const INLINE_CODE = /`[^`\n]+`/g;
// [S1], or several ids in one bracket: [S1, S3].
export const CITATION = /\[(S\d+(?:\s*,\s*S\d+)*)\]/g;

/** Splits prose into text, inline code and citation tokens, the way the UI renders it. */
export function tokenizeInline(text: string): InlineToken[] {
  const tokens: InlineToken[] = [];
  const pushProse = (prose: string) => {
    let last = 0;
    for (const m of prose.matchAll(CITATION)) {
      if (m.index > last) tokens.push({ kind: "text", text: prose.slice(last, m.index) });
      tokens.push({ kind: "citation", ids: m[1]!.split(",").map((id) => id.trim()) });
      last = m.index + m[0].length;
    }
    if (last < prose.length) tokens.push({ kind: "text", text: prose.slice(last) });
  };
  let last = 0;
  for (const m of text.matchAll(INLINE_CODE)) {
    pushProse(text.slice(last, m.index));
    tokens.push({ kind: "code", text: m[0].slice(1, -1) });
    last = m.index + m[0].length;
  }
  pushProse(text.slice(last));
  return tokens;
}

const FENCE = /^\s*(```|~~~)/;
const HEADING = /^\s{0,3}#{1,6}\s+(.*)$/;
const LIST_ITEM = /^\s*([-*+]|\d+[.)])\s+(.*)$/;

export function parseAnswer(text: string): ParsedAnswer {
  const blocks: AnswerBlock[] = [];
  let paragraph: string[] = [];
  let list: { ordered: boolean; items: string[] } | undefined;
  let code: string[] | undefined;

  const flushParagraph = () => {
    if (paragraph.length > 0) blocks.push({ kind: "paragraph", text: paragraph.join(" ") });
    paragraph = [];
  };
  const flushList = () => {
    if (list) blocks.push({ kind: "list", ...list });
    list = undefined;
  };

  for (const line of text.replace(/\r\n/g, "\n").split("\n")) {
    if (code) {
      if (FENCE.test(line)) {
        blocks.push({ kind: "code", text: code.join("\n") });
        code = undefined;
      } else {
        code.push(line);
      }
      continue;
    }
    if (FENCE.test(line)) {
      flushParagraph();
      flushList();
      code = [];
      continue;
    }
    if (line.trim() === "") {
      flushParagraph();
      flushList();
      continue;
    }
    const heading = HEADING.exec(line);
    if (heading) {
      flushParagraph();
      flushList();
      blocks.push({ kind: "heading", text: heading[1]!.trim() });
      continue;
    }
    const item = LIST_ITEM.exec(line);
    if (item) {
      flushParagraph();
      const ordered = /\d/.test(item[1]!);
      if (!list || list.ordered !== ordered) {
        flushList();
        list = { ordered, items: [] };
      }
      list.items.push(item[2]!.trim());
      continue;
    }
    if (list && /^\s/.test(line)) {
      // An indented line continues the previous list item.
      list.items[list.items.length - 1] += ` ${line.trim()}`;
      continue;
    }
    flushList();
    paragraph.push(line.trim());
  }

  const unclosedFence = code !== undefined;
  if (code) blocks.push({ kind: "code", text: code.join("\n") });
  flushParagraph();
  flushList();
  return { blocks, unclosedFence };
}
