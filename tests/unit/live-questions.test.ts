import { describe, expect, it } from "vitest";
import type { AnswerOutcome } from "../../src/lib/answer/answer";
import { checkExpectation } from "../../src/lib/answer/expectations";
import { checkCitations } from "../../src/lib/citations/validate";
import { LIVE_QUESTIONS } from "../../src/lib/answer/live-questions";
import { prepareChunks } from "../../src/lib/ingest/ingest";
import { fixturePage } from "../helpers/fixtures";

// The fixtures are real pages from the pinned corpus, chunked the same way as in ingestion.
const chunks = ["sql-createindex.html", "indexes-types.html"].flatMap((page) =>
  prepareChunks(page, fixturePage(page).html),
);

describe("LIVE_QUESTIONS support patterns", () => {
  const facts = LIVE_QUESTIONS.flatMap((q) =>
    q.expect.outcome === "answer" ? q.expect.facts : [],
  );

  it.each(facts.map((f) => [f.name, f] as const))(
    "'%s' matches a real chunk of the pinned docs",
    (_, fact) => {
      expect(chunks.some((c) => fact.support.test(c.content))).toBe(true);
    },
  );

  it("doesn't accept REINDEX's near-identical sentence as support for CREATE INDEX", () => {
    const reindex =
      "When this option is used, PostgreSQL will rebuild the index without taking any locks " +
      "that prevent concurrent inserts, updates, or deletes on the table";
    const noLockFact = facts.find((f) => /lock out/.test(f.name))!;
    expect(noLockFact.support.test(reindex)).toBe(false);
  });

  it("expects the out-of-corpus question to be an evidence-based refusal", () => {
    const outside = LIVE_QUESTIONS.find((q) => q.kind === "outside the corpus")!;
    expect(outside.expect).toEqual({ outcome: "refusal", refusalReason: "insufficient_evidence" });
    expect(chunks.some((c) => /redis|6379/i.test(c.content))).toBe(false);
  });
});

// Issue 2: right outcome, wrong content. These contradictory answers must fail.
describe("regression: live checks reject contradictory answers", () => {
  const passage = (pattern: RegExp) => chunks.find((c) => pattern.test(c.content))!.content;
  const defaultBtree = passage(/default method is btree/);
  // The CONCURRENTLY parameter's description: the passage the old checks accepted as support.
  const concurrent = passage(/build the index without taking any locks that prevent concurrent/);
  // The "Building Indexes Concurrently" section: correct support the old checks rejected.
  const concurrentSection = passage(/building indexes without locking out writes/);
  const question = (kind: string) => LIVE_QUESTIONS.find((q) => q.kind === kind)!;

  function answerOutcome(text: string, content: string): AnswerOutcome {
    return {
      kind: "answer",
      text,
      refusalReason: null,
      sources: [{ id: "S1", chunkId: "1", title: "t", headingPath: [], url: "u", content }],
      check: checkCitations(text, ["S1"]),
      rawText: text,
      stopReason: "end_turn",
      refusalCategory: null,
      model: { requested: "m", servedBy: "m", fallbackUsed: false },
      timings: {
        retrieval: { embedMs: 0, vectorMs: 0, ftsMs: 0, fuseMs: 0, totalMs: 0 },
        countMs: 0,
        generationMs: 0,
        validationMs: 0,
        totalMs: 0,
      },
      usage: { queryTokensEstimated: 0, countedInputTokens: 0, chat: [] },
    } as unknown as AnswerOutcome;
  }
  const verdict = (kind: string, text: string, content: string) =>
    checkExpectation(answerOutcome(text, content), question(kind).expect).passed;

  it.each([
    ["factual", "The default is GIN, not B-tree [S1].", "default"],
    [
      "procedural",
      "Never use CREATE INDEX CONCURRENTLY because it blocks all writes [S1].",
      "concurrent",
    ],
    ["procedural", "REINDEX CONCURRENTLY prevents writes [S1].", "concurrent"],
  ])("%s: fails %j", (kind, text, which) => {
    expect(verdict(kind, text, which === "default" ? defaultBtree : concurrent)).toBe(false);
  });

  const correctProcedural =
    "Use CREATE INDEX CONCURRENTLY, which builds the index without locking out writes [S1].";

  it("factual: fails a correct sentence followed by one that contradicts it", () => {
    const text =
      "CREATE INDEX creates a B-tree index by default [S1]. Actually the default is GIN [S1].";
    expect(verdict("factual", text, defaultBtree)).toBe(false);
  });

  it("factual: still passes a correct answer", () => {
    expect(
      verdict("factual", "CREATE INDEX creates a B-tree index by default [S1].", defaultBtree),
    ).toBe(true);
  });

  // The second free-tier live run (results/live/2026-10-19T04-43-11-841Z.json) answered
  // correctly and added an accurate note about REINDEX for existing indexes, which the blanket
  // REINDEX ban failed. Citations are collapsed to [S1] for this one-source harness.
  const liveAnswer =
    "To build an index without blocking concurrent writes (inserts, updates, or deletes) to the " +
    "table, specify the `CONCURRENTLY` option with `CREATE INDEX` [S1]. When rebuilding an " +
    "existing index with minimum locking of writes, use `REINDEX` with the `CONCURRENTLY` option " +
    "[S1].";

  it("procedural: passes a correct answer with an accurate note on rebuilding existing indexes", () => {
    expect(verdict("procedural", liveAnswer, concurrentSection)).toBe(true);
  });

  it.each([
    [
      "REINDEX offered as the way to build",
      "Use REINDEX CONCURRENTLY to build the index without blocking writes [S1].",
    ],
    [
      "REINDEX offered as an alternative",
      `${correctProcedural} You can also use REINDEX CONCURRENTLY instead [S1].`,
    ],
  ])("procedural: still fails %s", (_, text) => {
    expect(verdict("procedural", text, concurrentSection)).toBe(false);
  });

  it.each([
    ["the CONCURRENTLY parameter", "parameter"],
    ["the Building Indexes Concurrently section", "section"],
  ])("procedural: passes a correct answer citing %s", (_, which) => {
    expect(
      verdict(
        "procedural",
        correctProcedural,
        which === "section" ? concurrentSection : concurrent,
      ),
    ).toBe(true);
  });
});
