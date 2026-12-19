import * as cheerio from "cheerio";
import type { CheerioAPI } from "cheerio";
import type { AnyNode, Element } from "domhandler";

export interface Block {
  kind: "text" | "code";
  text: string;
}

/** One documentation section's own content, not including its subsections. */
export interface Section {
  page: string;
  anchor: string;
  title: string;
  headingPath: string[];
  blocks: Block[];
}

// DocBook classes that start a new section. Everything else inside a section is its content.
const SECTION_CLASSES = new Set([
  "part",
  "reference",
  "preface",
  "appendix",
  "chapter",
  "sect1",
  "sect2",
  "sect3",
  "sect4",
  "sect5",
  "simplesect",
  "refentry",
  "refsynopsisdiv",
  "refsect1",
  "refsect2",
  "refsect3",
]);

const HEADING_TAGS = new Set(["h1", "h2", "h3", "h4", "h5", "h6"]);

// Tags that end the current run of text. Anything else (a, code, em, span…) is inline.
const BLOCK_TAGS = new Set([
  ...HEADING_TAGS,
  "p",
  "div",
  "li",
  "ul",
  "ol",
  "dl",
  "dt",
  "dd",
  "blockquote",
  "br",
]);

// Admonition titles that read better attached to the paragraph after them ("Note: …").
const LABEL = /^(Note|Tip|Warning|Caution|Important)$/;

export function normalizeSpace(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

/** "11.2.1. B-Tree" → "B-Tree", "Chapter 11. Indexes" → "Indexes". */
export function cleanHeading(raw: string): string {
  return normalizeSpace(raw)
    .replace(/^(Chapter|Appendix|Part)\s+[0-9A-Z]+\.\s*/, "")
    .replace(/^[0-9A-Z]+(\.[0-9]+)*\.\s+/, "");
}

function isTag(node: AnyNode): node is Element {
  return node.type === "tag";
}

function hasClass(el: Element, className: string): boolean {
  return (el.attribs.class ?? "").split(/\s+/).includes(className);
}

function isSection(el: Element): boolean {
  return [...SECTION_CLASSES].some((c) => hasClass(el, c));
}

function headingText($: CheerioAPI, el: Element | undefined): string | undefined {
  const text = el ? cleanHeading($(el).text()) : "";
  return text === "" ? undefined : text;
}

/** A section's heading: in its titlepage (sect*), a direct h2/h3 (refsect*), or refnamediv (refentry). */
function sectionHeading($: CheerioAPI, el: Element): string | undefined {
  const section = $(el);
  return (
    headingText($, section.children("div.titlepage").find("h1, h2, h3, h4, h5, h6").get(0)) ??
    headingText($, section.children("h1, h2, h3, h4, h5, h6").get(0)) ??
    headingText($, section.children("div.refnamediv").children("h2").get(0))
  );
}

/** Splits an element's content into paragraphs, list items, tables and code blocks. */
function extractBlocks($: CheerioAPI, node: AnyNode): Block[] {
  const blocks: Block[] = [];
  let buffer = "";
  const flush = () => {
    const text = normalizeSpace(buffer);
    if (text !== "") blocks.push({ kind: "text", text });
    buffer = "";
  };
  const walk = (current: AnyNode) => {
    if (current.type === "text") {
      buffer += current.data;
      return;
    }
    if (!isTag(current)) return;
    if (current.name === "pre") {
      flush();
      const code = $(current).text().replace(/\s+$/, "");
      if (code.trim() !== "") blocks.push({ kind: "code", text: code });
      return;
    }
    if (current.name === "table") {
      flush();
      const rows = $(current)
        .find("tr")
        .toArray()
        .map((tr) =>
          $(tr)
            .children("th, td")
            .toArray()
            .map((cell) => normalizeSpace($(cell).text()))
            .join(" | "),
        )
        .filter((row) => row.replace(/[|\s]/g, "") !== "");
      if (rows.length > 0) blocks.push({ kind: "text", text: rows.join("\n") });
      return;
    }
    const isBlock = BLOCK_TAGS.has(current.name);
    if (isBlock) flush();
    if (current.name === "li") buffer = "- ";
    for (const child of current.children) walk(child);
    if (isBlock) flush();
  };
  walk(node);
  flush();
  return mergeLabels(blocks);
}

function mergeLabels(blocks: Block[]): Block[] {
  const merged: Block[] = [];
  for (let i = 0; i < blocks.length; i++) {
    const block = blocks[i]!;
    const next = blocks[i + 1];
    if (block.kind === "text" && LABEL.test(block.text) && next?.kind === "text") {
      merged.push({ kind: "text", text: `${block.text}: ${next.text}` });
      i++;
    } else {
      merged.push(block);
    }
  }
  return merged;
}

/** Turns one documentation page into sections, in document order. */
export function parsePage(page: string, html: string): Section[] {
  const $ = cheerio.load(html);
  const root = $("#docContent");
  if (root.length === 0) throw new Error(`${page}: no #docContent element`);
  // Navigation, tables of contents and the "#" permalink markers next to headings aren't content.
  root.find(".navheader, .navfooter, div.toc, a.id_link").remove();

  const top = root.find("div").toArray().find(isSection);
  if (!top) throw new Error(`${page}: no section element found`);
  const title = sectionHeading($, top) ?? page;
  const sections: Section[] = [];

  const visit = (el: Element, parentPath: string[], parentAnchor: string) => {
    const heading = sectionHeading($, el);
    const headingPath = heading ? [...parentPath, heading] : parentPath;
    const anchor = el.attribs.id ?? parentAnchor;
    const blocks: Block[] = [];
    const subsections: Element[] = [];
    let skippedHeading = false;

    for (const child of el.children) {
      if (isTag(child) && isSection(child)) {
        subsections.push(child);
      } else if (isTag(child) && hasClass(child, "titlepage")) {
        continue;
      } else if (isTag(child) && HEADING_TAGS.has(child.name) && !skippedHeading) {
        skippedHeading = true; // the refsect* heading itself
      } else if (isTag(child) && hasClass(child, "refnamediv")) {
        // "CREATE INDEX — define a new index": keep the purpose line, skip the h2 above it.
        for (const part of child.children) {
          if (!(isTag(part) && part.name === "h2")) blocks.push(...extractBlocks($, part));
        }
      } else {
        blocks.push(...extractBlocks($, child));
      }
    }

    if (blocks.length > 0) sections.push({ page, anchor, title, headingPath, blocks });
    for (const sub of subsections) visit(sub, headingPath, anchor);
  };

  visit(top, [], top.attribs.id ?? "");
  return sections;
}
