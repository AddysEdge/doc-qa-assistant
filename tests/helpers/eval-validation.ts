import type { EvalItem, ItemType, Split } from "../../src/lib/eval/dataset";
import { RUBRIC_V1, type JudgeInput, type Rubric } from "../../src/lib/eval/judge";
import type { HumanLabel, LabelTask } from "../../src/lib/eval/labels";
import { makeItem } from "./eval-items";
import { createFakeChat } from "./fake-chat";

// Synthetic judge validation: items that each name a fact ("fact-7"), an answer model that states
// it, and an oracle for the "true" decisions. Synthetic labels follow the oracle; a v1 judge says
// yes to everything (so it fails on calibration tasks) and a revised test rubric follows the oracle.

const ANSWERABLE: ItemType[] = ["single_fact", "synthesis", "procedural"];

/** `perType` answerable items of each type, numbered from `from`. */
export function factItems(perType: number, split: Split = "dev", from = 0): EvalItem[] {
  return ANSWERABLE.flatMap((type, t) =>
    Array.from({ length: perType }, (_, i) => {
      const n = from + t * perType + i;
      return makeItem({
        id: `${split}-${n}`,
        split,
        type,
        question: `What is true of fact-${n}?`,
        expected_key_points: [`fact-${n} holds`],
      });
    }),
  );
}

const fact = (text: string) => /fact-\d+/.exec(text)?.[0] ?? "";

/** States the question's fact in one sentence citing S1. */
export function factAnswerModel() {
  return createFakeChat((request) => ({
    text: `Statement about ${fact(request.userMessage.split("<question>")[1] ?? request.userMessage)} [S1].`,
  }));
}

/** The decisions as they really are: a key point is present if the answer names its fact, and a
 * sentence is supported unless the task borrowed a key point (a calibration task). */
export function truth(keyPoints: string[], sentences: string[]) {
  const answer = sentences.join(" ");
  const present = keyPoints.map((k) => answer.includes(fact(k)));
  return { present, supported: sentences.map(() => present.every(Boolean)) };
}

export const truthOf = (input: JudgeInput) =>
  truth(
    input.keyPoints,
    input.sentences.map((s) => s.text),
  );

/** A revised rubric for tests only: v9, so it's never mistaken for a real version. */
export const TEST_RUBRIC_V2: Rubric = {
  version: "v9",
  system: `${RUBRIC_V1.system.replace('"rubric":"v1"', '"rubric":"v9"')}\n(Test revision.)`,
  context: "sentences",
};

/** A judge that answers under the rubric in its system prompt: v1 says yes to everything. */
export function oracleJudge() {
  return createFakeChat((request) => {
    const rubric = /"rubric":"(v\d+)"/.exec(request.system)?.[1] ?? "?";
    const all = (tag: string) =>
      [...request.userMessage.matchAll(new RegExp(`<${tag} index="\\d+">([^<]*)`, "g"))].map(
        (m) => m[1]!,
      );
    const keyPoints = all("key_point");
    const sentences = [...request.userMessage.matchAll(/<text>([^<]*)<\/text>/g)].map((m) => m[1]!);
    const t = truth(keyPoints, sentences);
    const yes = rubric === "v1";
    return {
      text: JSON.stringify({
        rubric,
        key_points: t.present.map((p, index) => ({ index, present: yes || p })),
        sentences: t.supported.map((s, index) => ({ index, supported: yes || s })),
      }),
    };
  });
}

/** Synthetic test labels: the oracle's decisions, for exactly the task's input. */
export function oracleLabel(task: LabelTask): HumanLabel {
  const t = truthOf(task.input);
  return {
    task: task.id,
    inputHash: task.inputHash,
    key_points: t.present,
    sentences: t.supported,
    labeledAt: "2026-10-20T00:00:00.000Z",
  };
}
