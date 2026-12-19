import { describe, expect, it } from "vitest";
import type { AnswerOutcome } from "../../src/lib/answer/answer";
import { checkExpectation, type Expectation } from "../../src/lib/answer/expectations";
import { REFUSAL_TEXT } from "../../src/lib/answer/refusal";
import { checkCitations } from "../../src/lib/citations/validate";

const SOURCES = [
  { id: "S1", content: "The name of the index method to be used. The default method is btree." },
  { id: "S2", content: "GIN indexes are inverted indexes." },
];

function outcome(over: Partial<AnswerOutcome> & { text: string }): AnswerOutcome {
  return {
    kind: "answer",
    refusalReason: null,
    sources: SOURCES.map((s) => ({ ...s, chunkId: s.id, title: "t", headingPath: [], url: "u" })),
    check: checkCitations(over.text, ["S1", "S2"]),
    rawText: over.text,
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
    usage: { queryTokensEstimated: 0, queryEmbeddingTokens: 0, countedInputTokens: 0, chat: [] },
    costUsd: { answer: 0, queryEmbedding: 0, reservation: 0 },
    spend: { countedUsd: 0, calls: [] },
    ...over,
  };
}

const FACTUAL: Expectation = {
  outcome: "answer",
  facts: [
    {
      name: "the default is B-tree",
      topic: /\bdefault\b/i,
      require: [/b-?tree/i],
      forbid: [/\bnot\s+b-?tree\b/i],
      support: /default method is btree/i,
    },
  ],
};
const OUT_OF_CORPUS: Expectation = { outcome: "refusal", refusalReason: "insufficient_evidence" };

describe("checkExpectation for answerable questions", () => {
  it("passes when the stating sentence cites a passage that supports it", () => {
    const result = checkExpectation(
      outcome({ text: "CREATE INDEX uses B-tree by default [S1]." }),
      FACTUAL,
    );
    expect(result).toMatchObject({ passed: true, problems: [] });
    expect(result.facts[0]!.supportedBy).toEqual(["S1"]);
  });

  it("fails a correct-looking claim that cites a passage which doesn't support it", () => {
    const result = checkExpectation(
      outcome({ text: "CREATE INDEX uses B-tree by default [S2]." }),
      FACTUAL,
    );
    expect(result.passed).toBe(false);
    expect(result.problems[0]).toMatch(/cites a passage that supports it/);
  });

  it("fails an answer that never states the expected fact", () => {
    const result = checkExpectation(
      outcome({ text: "CREATE INDEX uses GIN by default [S1]." }),
      FACTUAL,
    );
    expect(result.problems).toEqual(["the answer doesn't state: the default is B-tree"]);
  });

  it("fails when the outcome is a refusal", () => {
    const result = checkExpectation(
      outcome({ kind: "refusal", refusalReason: "insufficient_evidence", text: REFUSAL_TEXT }),
      FACTUAL,
    );
    expect(result.passed).toBe(false);
  });
});

describe("checkExpectation for out-of-corpus questions", () => {
  it("passes an evidence-based refusal: the model itself output the refusal sentence", () => {
    const result = checkExpectation(
      outcome({
        kind: "refusal",
        refusalReason: "insufficient_evidence",
        text: REFUSAL_TEXT,
        rawText: REFUSAL_TEXT,
      }),
      OUT_OF_CORPUS,
    );
    expect(result.passed).toBe(true);
  });

  it("fails a refusal caused by broken citations, even though the user sees the same sentence", () => {
    const result = checkExpectation(
      outcome({
        kind: "refusal",
        refusalReason: "validation_failed",
        text: REFUSAL_TEXT,
        rawText: "Redis uses 6379.",
      }),
      OUT_OF_CORPUS,
    );
    expect(result.passed).toBe(false);
    expect(result.problems[0]).toMatch(/validation_failed/);
  });

  it("fails an answer", () => {
    expect(
      checkExpectation(outcome({ text: "Redis uses port 6379 [S1]." }), OUT_OF_CORPUS).passed,
    ).toBe(false);
  });
});
