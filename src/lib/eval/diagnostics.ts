import type { AnswerOutcome } from "../answer/answer";
import { sentencePolicyFor, type FormatProblemCode } from "../answer/protocol";
import { parseAnswer } from "../citations/markdown";
import { citedSentences, type CitationFailure } from "../citations/validate";
import type { JudgeVerdict } from "./metrics";

// Check the allowlists at runtime too. Checkpoints contain JSON and can predate the current types.
const DECODER_CODES = {
  malformed_json: true,
  unexpected_shape: true,
  unexpected_field: true,
  empty_answer: true,
  refusal_with_units: true,
  empty_sentence: true,
  markdown_in_sentence: true,
  embedded_citation: true,
  multiple_sentences: true,
  unmarked_ellipsis: true,
  malformed_inline_code: true,
  refusal_text_in_answer: true,
  missing_sources: true,
  invalid_source_id: true,
  unsafe_sql: true,
  render_mismatch: true,
} satisfies Record<FormatProblemCode, true>;

const CITATION_CODES = {
  empty: true,
  unclosed_code_block: true,
  forged_ids: true,
  uncited_sentences: true,
} satisfies Record<CitationFailure, true>;

function knownCodes<T extends string>(
  codes: readonly T[] | undefined,
  allowed: Record<T, true>,
): T[] | null {
  return codes ? [...new Set(codes.filter((code) => Object.hasOwn(allowed, code)))] : null;
}

const SYNOPSES = [
  ["generated-as-identity", /\bGENERATED\s*(?:\.{3,}|…)\s*AS\s+IDENTITY\b/i],
  ["grant-to-public", /\bGRANT\s*(?:\.{3,}|…)\s*TO\s+PUBLIC\b/i],
  ["alter-table-detach-partition", /\bALTER\s+TABLE\s*(?:\.{3,}|…)\s*DETACH\s+PARTITION\b/i],
] as const;

export interface ItemDiagnostics {
  /** Null means that this check was not recorded. An empty array means no known failures. */
  decoderFailures: FormatProblemCode[] | null;
  citationFailures: CitationFailure[] | null;
  sqlSynopses: {
    target: (typeof SYNOPSES)[number][0];
    /** Matching served prose sentences. Null when there was no served answer to inspect. */
    sentences: number | null;
    /** Matching fenced code blocks, which have no sentence verdict. */
    codeBlocks: number | null;
    support: "absent" | "unmeasured" | "unsupported" | "supported";
  }[];
}

/** Use the stored outcome and the verdict for its exact grading input. Export codes and counts only. */
export function itemDiagnostics(
  outcome: AnswerOutcome | null,
  verdict: JudgeVerdict | null,
): ItemDiagnostics {
  // This is the same sentence order judgeInputFor uses. Fenced SQL has no sentence verdict.
  const sentences =
    outcome?.kind === "answer"
      ? citedSentences(outcome.text, sentencePolicyFor(outcome.structured?.protocol))
      : null;
  const codeBlocks =
    outcome?.kind === "answer"
      ? parseAnswer(outcome.text).blocks.filter((block) => block.kind === "code")
      : [];
  const judgments = new Map(verdict?.sentences.map(({ index, supported }) => [index, supported]));
  return {
    decoderFailures: knownCodes(
      outcome?.stopReason === "refusal"
        ? undefined
        : outcome?.structured?.problems?.map(({ code }) => code),
      DECODER_CODES,
    ),
    citationFailures: knownCodes(outcome?.check?.failures, CITATION_CODES),
    sqlSynopses: SYNOPSES.map(([target, pattern]) => {
      if (!sentences) return { target, sentences: null, codeBlocks: null, support: "unmeasured" };
      const matching = sentences.flatMap(({ text }, index) =>
        pattern.test(text) ? [judgments.get(index)] : [],
      );
      const blocks = codeBlocks.filter(({ text }) => pattern.test(text)).length;
      if (!matching.length && !blocks)
        return { target, sentences: 0, codeBlocks: 0, support: "absent" };
      const support = matching.includes(false)
        ? "unsupported"
        : blocks === 0 && matching.every((value) => value === true)
          ? "supported"
          : "unmeasured";
      return { target, sentences: matching.length, codeBlocks: blocks, support };
    }),
  };
}
