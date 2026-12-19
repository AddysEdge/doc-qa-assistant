import { describe, expect, it } from "vitest";
import type { AnswerOutcome } from "../../src/lib/answer/answer";
import type { EvalItem, ItemType } from "../../src/lib/eval/dataset";
import {
  agreementReport,
  agreementStats,
  buildPacket,
  CALIBRATION_TASKS,
  MIN_NEGATIVES,
  packetProblems,
  REVALIDATION_TASKS,
  revisePacket,
  type HumanLabel,
  type LabelPacket,
} from "../../src/lib/eval/labels";
import type { JudgeVerdict } from "../../src/lib/eval/metrics";
import { makeItem } from "../helpers/eval-items";
import { outcome, source } from "../helpers/eval-outcomes";

// 20 answered items of each answerable type, like dev's 60: enough for 25 real tasks, 12
// calibration ones, and 10 new tasks for a revalidation.
const items: EvalItem[] = (["single_fact", "synthesis", "procedural"] as ItemType[]).flatMap(
  (type, t) =>
    Array.from({ length: 20 }, (_, i) =>
      makeItem({ id: `${type}-${i}`, type, expected_key_points: [`point ${t}-${i}`] }),
    ),
);
const outcomes = new Map<string, AnswerOutcome>(
  items.map((item, n) => [
    item.id,
    outcome(`Sentence ${n} [S1].`, [
      source("S1", `u${n}`, `Passage ${n}.`),
      source("S2", `v${n}`, `Other ${n}.`),
    ]),
  ]),
);

const at = new Date("2026-10-20T00:00:00Z");
const packetSource = { runId: "run-1", judgeId: "judge-1", rubric: "v1", items, outcomes, at };

describe("buildPacket", () => {
  const packet = buildPacket(packetSource);

  it("mixes 25 real tasks, stratified by type, with the calibration tasks, under neutral ids", () => {
    const real = packet.tasks.filter((t) => !t.calibration);
    expect(real).toHaveLength(25);
    const typeOf = (id: string) => items.find((i) => i.id === id)!.type;
    expect(real.filter((t) => typeOf(t.itemId) === "single_fact")).toHaveLength(9);
    expect(packet.tasks.filter((t) => t.calibration)).toHaveLength(CALIBRATION_TASKS);
    expect(packet.tasks.map((t) => t.id)).toEqual(
      packet.tasks.map((_, i) => `t${String(i + 1).padStart(2, "0")}`),
    );
    expect(new Set(packet.tasks.map((t) => t.itemId)).size).toBe(packet.tasks.length);
  });

  it("gives each calibration task a borrowed key point and a passage from another item", () => {
    for (const task of packet.tasks.filter((t) => t.calibration)) {
      const own = items.find((i) => i.id === task.itemId)!;
      const donor = items.find((i) => i.id === task.calibration!.keyPointFrom)!;
      expect(task.input.keyPoints).toEqual([
        ...own.expected_key_points,
        donor.expected_key_points[0],
      ]);
      const swapped = task.input.sentences[task.calibration!.sentence]!.passages[0]!.content;
      expect(outcomes.get(donor.id)!.sources.map((s) => s.content)).toContain(swapped);
    }
  });

  it("is deterministic for a run", () => {
    const again = buildPacket(packetSource);
    expect(again.tasks.map((t) => t.itemId)).toEqual(packet.tasks.map((t) => t.itemId));
  });
});

describe("agreementStats", () => {
  it("matches a hand-computed Cohen's kappa", () => {
    // 10 pairs: 4 yes/yes, 1 yes/no, 1 no/yes, 4 no/no. po = 0.8, pe = 0.5, kappa = 0.6.
    const pairs: [boolean, boolean][] = [
      ...Array<[boolean, boolean]>(4).fill([true, true]),
      [true, false],
      [false, true],
      ...Array<[boolean, boolean]>(4).fill([false, false]),
    ];
    const s = agreementStats(pairs);
    expect(s.agreement).toBeCloseTo(0.8, 9);
    expect(s.kappa).toBeCloseTo(0.6, 9);
    expect(s.humanNo).toBe(5);
  });

  it("leaves kappa undefined when both raters always say the same single answer", () => {
    expect(
      agreementStats([
        [true, true],
        [true, true],
      ]).kappa,
    ).toBeNull();
  });
});

describe("agreementReport", () => {
  const packet = buildPacket(packetSource);
  const label = (taskId: string, yes: boolean): HumanLabel => {
    const task = packet.tasks.find((t) => t.id === taskId)!;
    return {
      task: taskId,
      inputHash: task.inputHash,
      key_points: task.input.keyPoints.map(() => yes),
      sentences: task.input.sentences.map(() => yes),
      labeledAt: "x",
    };
  };
  const verdict = (taskId: string, yes: boolean): JudgeVerdict => {
    const task = packet.tasks.find((t) => t.id === taskId)!;
    return {
      rubric: "v1",
      key_points: task.input.keyPoints.map((_, index) => ({ index, present: yes })),
      sentences: task.input.sentences.map((_, index) => ({ index, supported: yes })),
    };
  };

  it("passes with full agreement and enough human 'no' labels", () => {
    // Calibration tasks labeled "no" by both, the rest "yes" by both.
    const labels = packet.tasks.map((t) => label(t.id, !t.calibration));
    const verdicts = new Map(packet.tasks.map((t) => [t.id, verdict(t.id, !t.calibration)]));
    const report = agreementReport(packet, labels, verdicts);
    expect(report.keyPoints.agreement).toBe(1);
    expect(report.sentences.humanNo).toBeGreaterThanOrEqual(MIN_NEGATIVES);
    expect(report.passes).toBe(true);
  });

  it("fails without enough negatives, or below 85% agreement", () => {
    const allYes = packet.tasks.map((t) => label(t.id, true));
    const yesVerdicts = new Map(packet.tasks.map((t) => [t.id, verdict(t.id, true)]));
    const noNegatives = agreementReport(packet, allYes, yesVerdicts);
    expect(noNegatives.passes).toBe(false);
    expect(noNegatives.problems.join()).toMatch(/human "no" labels/);

    const labels = packet.tasks.map((t) => label(t.id, !t.calibration));
    const disagree = new Map(packet.tasks.map((t) => [t.id, verdict(t.id, true)])); // judge says yes to all
    expect(agreementReport(packet, labels, disagree).passes).toBe(false);
  });

  it("reports tasks that are missing a label or a verdict", () => {
    const report = agreementReport(packet, [], new Map());
    expect(report.problems).toContain(`${packet.tasks[0]!.id} has no human label`);
    expect(report.passes).toBe(false);
  });
});

describe("revalidation rounds", () => {
  const round1 = buildPacket(packetSource);
  const revises = { round: 1, packetSha256: "p", agreementSha256: "a" };
  const v2 = { judgeId: "judge-2", rubric: "v2", items, outcomes, at };
  const round2 = revisePacket([round1], revises, v2);
  const labelFor = (packet: LabelPacket, id: string): HumanLabel => {
    const task = packet.tasks.find((t) => t.id === id)!;
    const yes = !task.calibration;
    return {
      task: id,
      inputHash: task.inputHash,
      key_points: task.input.keyPoints.map(() => yes),
      sentences: task.input.sentences.map(() => yes),
      labeledAt: "x",
    };
  };
  const verdictsFor = (packet: LabelPacket, rubric: string) =>
    new Map(
      packet.tasks.map((t): [string, JudgeVerdict] => [
        t.id,
        {
          rubric,
          key_points: t.input.keyPoints.map((_, index) => ({ index, present: !t.calibration })),
          sentences: t.input.sentences.map((_, index) => ({ index, supported: !t.calibration })),
        },
      ]),
    );
  const round2Labels = round2.tasks.map((t) => labelFor(round2, t.id));

  it("needs a revised rubric", () => {
    expect(() => revisePacket([round1], revises, { ...v2, rubric: "v1" })).toThrow(
      /revise the rubric/,
    );
  });

  it("keeps every real and calibration task, reusing labels only for identical inputs, and adds new tasks", () => {
    expect(round2.round).toBe(2);
    expect(round2.runId).toBe(round1.runId);
    const old = new Map(round1.tasks.map((t) => [t.inputHash, t]));
    const reused = round2.tasks.filter((t) => t.reused);
    expect(reused).toHaveLength(round1.tasks.length);
    for (const t of reused) expect(old.get(t.inputHash)!.id).toBe(t.reused!.task);
    const fresh = round2.tasks.filter((t) => !t.reused);
    expect(fresh).toHaveLength(REVALIDATION_TASKS);
    const usedBefore = new Set(
      round1.tasks.flatMap((t) => [t.itemId, t.calibration?.keyPointFrom ?? t.itemId]),
    );
    for (const t of fresh) {
      expect(t.calibration).toBeNull();
      expect(usedBefore.has(t.itemId)).toBe(false);
    }
    expect(round2.tasks.filter((t) => t.calibration)).toHaveLength(CALIBRATION_TASKS);
    expect(packetProblems(round2, [round1])).toEqual([]);
  });

  it("asks for a new label when a real task's input changed", () => {
    const task = round1.tasks.find((t) => !t.calibration)!;
    const changed = new Map(outcomes);
    changed.set(
      task.itemId,
      outcome("A different sentence [S1].", outcomes.get(task.itemId)!.sources),
    );
    const revised = revisePacket([round1], revises, { ...v2, outcomes: changed });
    const rebuilt = revised.tasks.find((t) => t.itemId === task.itemId && !t.calibration)!;
    expect(rebuilt.reused).toBeNull();
    expect(rebuilt.inputHash).not.toBe(task.inputHash);
  });

  it("passes on v2 verdicts, but v1 verdicts never satisfy a v2 round", () => {
    expect(agreementReport(round2, round2Labels, verdictsFor(round2, "v2"), [round1]).passes).toBe(
      true,
    );
    const v1 = agreementReport(round2, round2Labels, verdictsFor(round2, "v1"), [round1]);
    expect(v1.passes).toBe(false);
    expect(v1.problems.join()).toMatch(/under rubric v1, not v2/);
  });

  it("doesn't count a label whose task id matches but whose input doesn't", () => {
    const shifted = round2Labels.map((l) => ({ ...l, inputHash: "another-input" }));
    const report = agreementReport(round2, shifted, verdictsFor(round2, "v2"), [round1]);
    expect(report.passes).toBe(false);
    expect(report.problems.join()).toMatch(/label is for a different input/);
  });

  it("rejects a revalidation without new tasks, without the calibration tasks, or keeping the rubric", () => {
    const noFresh = { ...round2, tasks: round2.tasks.filter((t) => t.reused) };
    expect(packetProblems(noFresh, [round1]).join()).toMatch(/0 new real tasks/);
    const noCalibration = { ...round2, tasks: round2.tasks.filter((t) => !t.calibration) };
    expect(packetProblems(noCalibration, [round1]).join()).toMatch(/calibration/);
    const sameRubric = { ...round2, rubric: "v1", judgeId: round1.judgeId };
    expect(packetProblems(sameRubric, [round1]).join()).toMatch(/keeps round 1's rubric/);
  });
});
