import { describe, expect, it } from "vitest";
import { tokenizeInline } from "../../src/lib/citations/markdown";

describe("tokenizeInline (shared by the validator and the UI)", () => {
  it("treats brackets inside inline code as code, and finds citations outside it", () => {
    expect(tokenizeInline("Run `SELECT [S1]` now [S2].")).toEqual([
      { kind: "text", text: "Run " },
      { kind: "code", text: "SELECT [S1]" },
      { kind: "text", text: " now " },
      { kind: "citation", ids: ["S2"] },
      { kind: "text", text: "." },
    ]);
  });

  it("reads comma lists and citations inside bold text", () => {
    expect(tokenizeInline("**B-trees [S1, S3]**")).toEqual([
      { kind: "text", text: "**B-trees " },
      { kind: "citation", ids: ["S1", "S3"] },
      { kind: "text", text: "**" },
    ]);
  });

  it("leaves an unmatched backtick as text", () => {
    expect(tokenizeInline("a ` b [S1]")).toEqual([
      { kind: "text", text: "a ` b " },
      { kind: "citation", ids: ["S1"] },
    ]);
  });
});
