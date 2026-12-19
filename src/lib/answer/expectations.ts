import { citedSentences } from "../citations/validate";
import { sentencePolicyFor } from "./protocol";
import type { AnswerOutcome, RefusalReason } from "./answer";
import { REFUSAL_TEXT } from "./refusal";

/**
 * One fact a correct answer must state, checked with narrow, deterministic patterns:
 * - some sentence about `topic` must match every `require` pattern (the positive claim and the
 *   right command) and no `forbid` pattern;
 * - no sentence about `topic` may match a `forbid` pattern (a negation, a contradiction, the wrong
 *   command), even if another sentence states the fact correctly;
 * - the stating sentence must cite a passage whose text matches `support`.
 *
 * Limits: the patterns read one sentence at a time and know only the wordings written into them.
 * A paraphrase they don't anticipate can fail a correct answer (a false failure, which exits
 * nonzero and gets looked at), and a contradiction phrased in a way no `forbid` pattern covers
 * can slip through. They don't judge completeness or whether the support passage says exactly
 * what the sentence claims. That's the M4 judge and the human-reviewed labels.
 */
export interface FactExpectation {
  name: string;
  topic: RegExp;
  require: RegExp[];
  forbid: RegExp[];
  support: RegExp;
}

export type Expectation =
  | { outcome: "answer"; facts: FactExpectation[] }
  | { outcome: "refusal"; refusalReason: RefusalReason };

export interface ExpectationResult {
  passed: boolean;
  problems: string[];
  /** For each fact: sentences that state it, sentences that contradict it, supporting sources. */
  facts: { name: string; statedIn: string[]; contradictedIn: string[]; supportedBy: string[] }[];
}

export function checkExpectation(outcome: AnswerOutcome, expected: Expectation): ExpectationResult {
  const problems: string[] = [];
  const facts: ExpectationResult["facts"] = [];

  if (expected.outcome === "refusal") {
    if (outcome.kind !== "refusal") {
      problems.push(`expected a refusal, got an answer`);
    } else if (outcome.refusalReason !== expected.refusalReason) {
      // e.g. a validation_failed refusal (broken citations) is not an evidence-based refusal.
      problems.push(`refused for "${outcome.refusalReason}", expected "${expected.refusalReason}"`);
    } else if (
      expected.refusalReason === "insufficient_evidence" &&
      outcome.rawText?.trim() !== REFUSAL_TEXT
    ) {
      problems.push("the model's own output was not exactly the refusal sentence");
    }
    return { passed: problems.length === 0, problems, facts };
  }

  if (outcome.kind !== "answer") {
    problems.push(`expected an answer, got a refusal ("${outcome.refusalReason}")`);
    return { passed: false, problems, facts };
  }
  if (!outcome.check?.ok) problems.push("the citation check did not pass");

  const sources = new Map(outcome.sources.map((s) => [s.id, s]));
  const sentences = citedSentences(outcome.text, sentencePolicyFor(outcome.structured?.protocol));
  for (const fact of expected.facts) {
    const onTopic = sentences.filter((s) => fact.topic.test(s.text));
    const forbidden = (text: string) => fact.forbid.some((p) => p.test(text));
    const contradicting = onTopic.filter((s) => forbidden(s.text));
    const stating = onTopic.filter(
      (s) => fact.require.every((p) => p.test(s.text)) && !forbidden(s.text),
    );
    const supportedBy = [
      ...new Set(
        stating.flatMap((s) =>
          s.ids.filter((id) => fact.support.test(sources.get(id)?.content ?? "")),
        ),
      ),
    ];
    facts.push({
      name: fact.name,
      statedIn: stating.map((s) => s.text),
      contradictedIn: contradicting.map((s) => s.text),
      supportedBy,
    });
    if (contradicting.length > 0) {
      problems.push(`a sentence contradicts "${fact.name}": ${contradicting[0]!.text}`);
    }
    if (stating.length === 0) problems.push(`the answer doesn't state: ${fact.name}`);
    else if (supportedBy.length === 0) {
      problems.push(`no sentence stating "${fact.name}" cites a passage that supports it`);
    }
  }
  return { passed: problems.length === 0, problems, facts };
}
