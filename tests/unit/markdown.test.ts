import { describe, expect, it } from "vitest";
import { parseAnswer } from "../../src/lib/citations/markdown";

describe("parseAnswer", () => {
  it("joins wrapped lines into one paragraph and splits paragraphs at blank lines", () => {
    expect(parseAnswer("one\ntwo\n\nthree").blocks).toEqual([
      { kind: "paragraph", text: "one two" },
      { kind: "paragraph", text: "three" },
    ]);
  });

  it("reads unordered and ordered lists, with indented continuation lines", () => {
    expect(parseAnswer("- a\n  more\n* b\n\n1. first\n2) second").blocks).toEqual([
      { kind: "list", ordered: false, items: ["a more", "b"] },
      { kind: "list", ordered: true, items: ["first", "second"] },
    ]);
  });

  it("keeps fenced code verbatim, including blank lines and list-like lines", () => {
    const parsed = parseAnswer("Intro\n```sql\n- not a list\n\nSELECT 1;\n```\nAfter");
    expect(parsed.blocks).toEqual([
      { kind: "paragraph", text: "Intro" },
      { kind: "code", text: "- not a list\n\nSELECT 1;" },
      { kind: "paragraph", text: "After" },
    ]);
    expect(parsed.unclosedFence).toBe(false);
  });

  it("reports an unclosed fence", () => {
    expect(parseAnswer("```\nSELECT 1;").unclosedFence).toBe(true);
  });

  it("reads headings and handles CRLF line endings", () => {
    expect(parseAnswer("## Title\r\nBody").blocks).toEqual([
      { kind: "heading", text: "Title" },
      { kind: "paragraph", text: "Body" },
    ]);
  });
});
