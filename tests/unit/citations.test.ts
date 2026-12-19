import { describe, expect, it } from "vitest";
import { REFUSAL_TEXT } from "../../src/lib/answer/refusal";
import { checkCitations, splitSentences } from "../../src/lib/citations/validate";

const RETRIEVED = ["S1", "S2", "S3"];
const check = (answer: string) => checkCitations(answer, RETRIEVED);

describe("checkCitations: valid answers", () => {
  it("passes when every sentence cites a retrieved source", () => {
    const result = check(
      "B-trees handle range queries [S1]. Hash indexes handle equality [S2][S3].",
    );
    expect(result.ok).toBe(true);
    expect(result.citedIds).toEqual(["S1", "S2", "S3"]);
    expect(result.citationCount).toBe(3);
    expect(result.sentenceCount).toBe(2);
  });

  it("accepts a citation placed after the period", () => {
    expect(check("B-trees handle range queries. [S1] They are the default. [S2]").ok).toBe(true);
  });

  it("accepts comma-separated ids in one bracket", () => {
    expect(check("Both apply here [S1, S3].").citedIds).toEqual(["S1", "S3"]);
  });

  it("checks each list item on its own, including continuation lines", () => {
    const answer = [
      "Index types include:[S1]",
      "",
      "- B-tree, the default",
      "  for most data [S1].",
      "- GIN, for full-text search [S2].",
    ].join("\n");
    expect(check(answer).ok).toBe(true);
  });

  it("exempts fenced code blocks, but not the sentence before them", () => {
    const cited =
      "Build it concurrently [S2]:\n\n```sql\nCREATE INDEX CONCURRENTLY i ON t (c);\n```";
    expect(check(cited).ok).toBe(true);
    const uncited = "Build it concurrently:\n\n```sql\nCREATE INDEX CONCURRENTLY i ON t (c);\n```";
    expect(check(uncited).failures).toContain("uncited_sentences");
  });

  it("doesn't split sentences at e.g. or i.e.", () => {
    expect(splitSentences("Use an index, e.g. A B-tree [S1].")).toHaveLength(1);
  });
});

describe("checkCitations: failures", () => {
  it("flags a forged source id, even next to a valid one", () => {
    const result = check("B-trees handle range queries [S1][S9].");
    expect(result.ok).toBe(false);
    expect(result.failures).toEqual(["forged_ids"]);
    expect(result.forgedIds).toEqual(["S9"]);
    expect(result.forgedCount).toBe(1);
  });

  it("treats a sentence citing only a forged id as uncited too", () => {
    const result = check("B-trees are fast [S7].");
    expect(result.failures).toEqual(["forged_ids", "uncited_sentences"]);
  });

  it("flags a sentence with no citation, and reports which one", () => {
    const result = check("B-trees handle range queries [S1]. They are always the best choice.");
    expect(result.ok).toBe(false);
    expect(result.uncitedSentences).toEqual(["They are always the best choice."]);
  });

  it("treats headings as prose that needs a citation", () => {
    expect(check("# Index types\nB-trees are the default [S1].").failures).toContain(
      "uncited_sentences",
    );
  });

  it("fails an answer with no prose at all", () => {
    expect(check("```sql\nSELECT 1;\n```").failures).toContain("empty");
    expect(check("   ").failures).toContain("empty");
  });

  it("fails an unclosed code fence instead of exempting everything after it", () => {
    expect(check("Run this [S1]:\n```sql\nSELECT 1;").failures).toContain("unclosed_code_block");
  });
});

describe("checkCitations: refusals", () => {
  it("accepts the exact refusal sentence", () => {
    const result = check(REFUSAL_TEXT);
    expect(result).toMatchObject({ ok: true, isRefusal: true, citedIds: [] });
  });

  it("accepts surrounding whitespace, but nothing looser", () => {
    expect(check(`  ${REFUSAL_TEXT}\n`).isRefusal).toBe(true);
    expect(check("I can't find this in the PostgreSQL docs").isRefusal).toBe(false);
    expect(check("Sorry, I can't find this in the PostgreSQL docs.").ok).toBe(false);
  });

  it("allows the refusal sentence next to cited facts without citing it", () => {
    const result = check(`B-trees support ranges [S1]. ${REFUSAL_TEXT}`);
    expect(result.ok).toBe(true);
    expect(result.isRefusal).toBe(false);
  });
});

// Issue 1: the check must read prose the way the UI renders it.
describe("regression: validation agrees with rendered prose", () => {
  it("flags an uncited sentence that starts with a lowercase letter", () => {
    const result = check("B-trees support ranges [S1]. hash indexes support ranges too.");
    expect(result.ok).toBe(false);
    expect(result.uncitedSentences).toEqual(["hash indexes support ranges too."]);
  });

  it("doesn't count a citation inside inline code, which renders as code", () => {
    const result = check("Run `SELECT [S1]` to see it.");
    expect(result.citationCount).toBe(0);
    expect(result.failures).toContain("uncited_sentences");
  });

  it("doesn't call bracketed text inside inline code a forged id", () => {
    expect(check("Array subscripts look like `a[S9]` [S1].").forgedIds).toEqual([]);
  });

  it("doesn't split a sentence at a period inside inline code", () => {
    expect(check("Run `SET x = 1. Then RESET x` to try it [S1].").ok).toBe(true);
  });

  it("still keeps abbreviations, trailing citations, lists and exact refusals", () => {
    expect(check("Use an index, e.g. a B-tree, for ranges [S1].").ok).toBe(true);
    expect(check("B-trees handle ranges. [S1] they are the default. [S2]").ok).toBe(true);
    expect(check("- first item [S1]\n- second item [S2]").ok).toBe(true);
    expect(check(REFUSAL_TEXT)).toMatchObject({ ok: true, isRefusal: true });
  });
});
