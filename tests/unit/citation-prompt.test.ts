// The citation prompt revision of 2026-10-24 (SPEC v1.22). The validator is unchanged: these tests
// pin that the answer which failed Stage A stays rejected, that the same content passes once
// every sentence carries its own citation, and that the revised prompt is a new evaluation
// identity. Whether a model follows the prompt is measured live, not here.
import { describe, expect, it } from "vitest";
import { SYSTEM_PROMPT } from "../../src/lib/answer/prompt";
import { checkCitations } from "../../src/lib/citations/validate";
import { promptIdentity } from "../../src/lib/eval/identity";

const IDS = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"];

// The procedural answer of results/live/2026-10-24T01-59-13-278Z.json, exactly as Haiku 5.5 wrote it.
const FAILED = [
  "To build an index without blocking writes, use the CONCURRENTLY option of CREATE INDEX [S1][S3]. A standard build locks out writes until it finishes, while reads continue [S3][S7].",
  "",
  "- A concurrent build performs two table scans and waits for existing transactions that could modify or use the index, so it takes longer and requires more total work [S1].",
  "- If the build fails, for example from a uniqueness violation, it leaves an INVALID index. That index is ignored for queries but still adds update overhead. The recommended recovery is to drop it and retry the concurrent build [S1].",
  "- Only one concurrent index build can run on a table at a time [S1].",
  "- For temporary tables, CREATE INDEX is always non-concurrent [S3].",
].join("\n");

// The prompt every run before the revision used (Gemini's Phase A run 560d23e9… records it).
const PREVIOUS_PROMPT_IDENTITY = "fdc362ac32990a5dc41b266d043790af38d92d8a109a4f353fc2bc9197a34de0";

describe("the citation rule on the answer that failed Stage A", () => {
  it("still rejects a bullet whose earlier sentences rely on the citation at its end", () => {
    const check = checkCitations(FAILED, IDS);
    expect(check).toMatchObject({ ok: false, failures: ["uncited_sentences"] });
    expect(check.uncitedSentences).toEqual([
      "If the build fails, for example from a uniqueness violation, it leaves an INVALID index.",
      "That index is ignored for queries but still adds update overhead.",
    ]);
  });

  it("accepts the same content once each sentence cites its own support", () => {
    const fixed = FAILED.replace(
      "it leaves an INVALID index. That index is ignored for queries but still adds update overhead.",
      "it leaves an INVALID index [S1].\n- That index is ignored for queries but still adds update overhead [S1].",
    );
    expect(checkCitations(fixed, IDS)).toMatchObject({ ok: true, failures: [] });
  });
});

describe("the revised citation prompt", () => {
  it("states the rule for sentences inside a bullet and asks for a check before replying", () => {
    expect(SYSTEM_PROMPT).toContain("including each sentence within the same bullet");
    expect(SYSTEM_PROMPT).toContain("does not cover the sentences before it");
    expect(SYSTEM_PROMPT).toContain("one sentence per bullet");
    expect(SYSTEM_PROMPT).toMatch(/Before you reply, silently check/);
  });

  it("is a new evaluation identity, so its runs never mix with earlier ones", () => {
    expect(promptIdentity()).toMatch(/^[0-9a-f]{64}$/);
    expect(promptIdentity()).not.toBe(PREVIOUS_PROMPT_IDENTITY);
  });
});
