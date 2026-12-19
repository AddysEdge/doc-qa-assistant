import { describe, expect, it } from "vitest";
import { cleanHeading, parsePage } from "../../src/lib/ingest/parse";
import { fixturePage } from "../helpers/fixtures";

const parse = (page: string) => parsePage(page, fixturePage(page).html);

describe("cleanHeading", () => {
  it.each([
    ["11.2.1. B-Tree", "B-Tree"],
    ["Chapter 11. Indexes", "Indexes"],
    ["F.3. auto_explain", "auto_explain"],
    ["B-Tree", "B-Tree"],
    ["CREATE INDEX", "CREATE INDEX"],
  ])("%s → %s", (raw, clean) => {
    expect(cleanHeading(raw)).toBe(clean);
  });
});

describe("parsePage on a chapter section page", () => {
  const sections = parse("indexes-types.html");

  it("makes one section per sect1/sect2, in document order", () => {
    expect(sections[0]?.anchor).toBe("INDEXES-TYPES");
    expect(sections[0]?.headingPath).toEqual(["Index Types"]);
    const btree = sections.find((s) => s.anchor === "INDEXES-TYPES-BTREE");
    expect(btree?.headingPath).toEqual(["Index Types", "B-Tree"]);
    expect(btree?.title).toBe("Index Types");
  });

  it("drops the # permalink markers and section numbers from headings", () => {
    for (const s of sections) {
      for (const h of s.headingPath) {
        expect(h).not.toMatch(/#|^\d/);
      }
    }
  });

  it("keeps a subsection's text out of its parent", () => {
    const parent = sections.find((s) => s.anchor === "INDEXES-TYPES");
    const btree = sections.find((s) => s.anchor === "INDEXES-TYPES-BTREE");
    const btreeFirst = btree?.blocks[0]?.text ?? "";
    expect(btreeFirst.length).toBeGreaterThan(20);
    expect(parent?.blocks.some((b) => b.text.includes(btreeFirst))).toBe(false);
  });

  it("keeps code as code blocks", () => {
    const code = sections.flatMap((s) => s.blocks).filter((b) => b.kind === "code");
    expect(code.length).toBeGreaterThan(0);
    expect(code.some((b) => b.text.includes("CREATE INDEX"))).toBe(true);
  });
});

describe("parsePage on a table-of-contents page", () => {
  it("returns no sections when the page is only a table of contents", () => {
    const html =
      '<div id="docContent"><div class="reference" id="SQL-COMMANDS">' +
      '<div class="titlepage"><h1 class="title">I. SQL Commands</h1></div>' +
      '<div class="toc"><a href="sql-abort.html">ABORT</a></div></div></div>';
    expect(parsePage("sql-commands.html", html)).toEqual([]);
  });

  it("still throws when a page has no recognizable section at all", () => {
    expect(() => parsePage("odd.html", '<div id="docContent"><p>Loose text</p></div>')).toThrow(
      /no section element/,
    );
  });
});

describe("parsePage on a reference page", () => {
  const sections = parse("sql-createindex.html");

  it("uses the command name as the title and top heading", () => {
    expect(sections[0]?.title).toBe("CREATE INDEX");
    expect(sections[0]?.headingPath).toEqual(["CREATE INDEX"]);
    expect(sections[0]?.blocks[0]?.text).toMatch(/define a new index/);
  });

  it("nests refsect2 under its refsect1", () => {
    const concurrently = sections.find((s) => s.anchor === "SQL-CREATEINDEX-CONCURRENTLY");
    expect(concurrently?.headingPath).toEqual([
      "CREATE INDEX",
      "Parameters",
      "Building Indexes Concurrently",
    ]);
  });

  it("includes the synopsis as code", () => {
    const synopsis = sections.find((s) => s.headingPath.at(-1) === "Synopsis");
    expect(synopsis?.blocks[0]?.kind).toBe("code");
  });

  it("attaches a Note label to the paragraph after it", () => {
    const blocks = sections.flatMap((s) => s.blocks);
    expect(blocks.some((b) => b.text.startsWith("Note: "))).toBe(true);
    expect(blocks.some((b) => b.text === "Note")).toBe(false);
  });
});
