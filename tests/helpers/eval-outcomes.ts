import type { AnswerOutcome } from "../../src/lib/answer/answer";
import { REFUSAL_TEXT } from "../../src/lib/answer/refusal";
import { checkCitations } from "../../src/lib/citations/validate";
import type { Source } from "../../src/lib/answer/prompt";

export const source = (id: string, url: string, content = `Passage ${id}.`): Source => ({
  id,
  chunkId: id,
  title: "t",
  headingPath: [],
  url,
  content,
});

/** A minimal AnswerOutcome for scoring tests: an answer, or the model's own refusal. */
export function outcome(
  text: string,
  sources: Source[],
  over: Partial<AnswerOutcome> = {},
): AnswerOutcome {
  const check = checkCitations(
    text,
    sources.map((s) => s.id),
  );
  const refusal = check.isRefusal || !check.ok;
  return {
    kind: refusal ? "refusal" : "answer",
    text: refusal ? REFUSAL_TEXT : text,
    refusalReason: check.isRefusal
      ? "insufficient_evidence"
      : check.ok
        ? null
        : "validation_failed",
    sources,
    check,
    rawText: text,
    stopReason: "end_turn",
    refusalCategory: null,
    model: { requested: "m", servedBy: "m", fallbackUsed: false },
    timings: {
      retrieval: { embedMs: 0, vectorMs: 0, ftsMs: 0, fuseMs: 0, totalMs: 0 },
      countMs: 0,
      generationMs: 0,
      validationMs: 0,
      totalMs: 1000,
    },
    usage: { queryTokensEstimated: 0, queryEmbeddingTokens: 0, countedInputTokens: 0, chat: [] },
    costUsd: { answer: 0.005, queryEmbedding: 0, reservation: 0.07 },
    spend: { countedUsd: 0.005, calls: [] },
    ...over,
  };
}
