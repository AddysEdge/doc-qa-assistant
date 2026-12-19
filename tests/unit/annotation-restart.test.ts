// An annotation restart: a new round that replaces a failed round's human annotations, for the
// same exact inputs and the same judge. Round 1's files stay as they are, its labels never count
// again, stored verdicts are reused only on an exact match, and nothing here calls a provider.
// A fake store and models in a scratch repository.
import { readFile, writeFile } from "node:fs/promises";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { AnswerOutcome } from "../../src/lib/answer/answer";
import { assertJudgingAllowed } from "../../src/lib/eval/guards";
import {
  judgeId,
  judgeInputHash,
  parserPolicyIdentity,
  PROSE_PREFIX_PARSER,
  RUBRIC_V2,
  RUBRIC_V2_SCHEMA,
  SCHEMA_PROTOCOL,
  type Judge,
  type VerdictParse,
} from "../../src/lib/eval/judge";
import {
  appendLabel,
  fileSha256,
  labelingProblems,
  loadRounds,
  resolveLabels,
  roundPaths,
  savePacket,
  sealedItems,
  tasksToLabel,
} from "../../src/lib/eval/label-files";
import {
  buildPacket,
  packetProblems,
  revisePacket,
  type HumanLabel,
  type LabelPacket,
  type LabelTask,
} from "../../src/lib/eval/labels";
import type { JudgeVerdict } from "../../src/lib/eval/metrics";
import type { EvalStore } from "../../src/lib/eval/store";
import {
  boundVerdicts,
  restartRound,
  roundBinding,
  validatedJudge,
  verifyAgreement,
  verdictItem,
  writeAgreement,
  writeJudgeTransition,
  writeParserAmendment,
} from "../../src/lib/eval/validation";
import { outcome, source } from "../helpers/eval-outcomes";
import { factItems, oracleLabel, truthOf } from "../helpers/eval-validation";
import { createFakeChat } from "../helpers/fake-chat";
import { scratchRepo } from "../helpers/scratch-repo";

let repo: ReturnType<typeof scratchRepo>;
const fake = createFakeChat(
  () => {
    throw new Error("a restart must not call a provider");
  },
  { structuredOutput: true },
);
const judge: Judge = { chat: fake.chat, rubric: RUBRIC_V2_SCHEMA };
const oldJudge: Judge = { chat: fake.chat, rubric: RUBRIC_V2, parser: PROSE_PREFIX_PARSER };
const items = factItems(20);
const outcomes = new Map<string, AnswerOutcome>(
  items.map((item, n) => [
    item.id,
    outcome(`- It says ${item.question.replace("?", "")} [S1].`, [
      source("S1", `u${n}`, `Passage ${n}.`),
      source("S2", `v${n}`, `Other ${n}.`),
    ]),
  ]),
);
const SCHEMA: VerdictParse = {
  policy: "verdict-schema-1",
  fingerprint: parserPolicyIdentity(SCHEMA_PROTOCOL),
  path: "schema",
};
const paths = (round = 1) => roundPaths(round, repo.root);
const allYes = (t: LabelTask): HumanLabel => ({
  task: t.id,
  inputHash: t.inputHash,
  key_points: t.input.keyPoints.map(() => true),
  sentences: t.input.sentences.map(() => true),
  labeledAt: "2026-10-25T00:00:00.000Z",
});
const oracleVerdict = (t: LabelTask): JudgeVerdict => {
  const truth = truthOf(t.input);
  return {
    rubric: "v2-schema",
    key_points: truth.present.map((present, index) => ({ index, present })),
    sentences: truth.supported.map((supported, index) => ({ index, supported })),
  };
};

/** A store holding the bound judge's verdicts of `packet`'s exact inputs, and its answers. */
function storeOf(
  packet: LabelPacket,
  over: {
    judgeKey?: string;
    parser?: VerdictParse;
    without?: number;
    answers?: typeof outcomes;
  } = {},
) {
  const key = over.judgeKey ?? judgeId(judge);
  const judgmentFor = vi.fn(async (run: string, item: string, j: string, inputHash: string) => {
    const i = packet.tasks.findIndex((t) => t.inputHash === inputHash && verdictItem(t) === item);
    if (i < 0 || i === over.without || j !== key || run !== packet.runId) return null;
    return {
      status: "done",
      inputHash,
      verdict: oracleVerdict(packet.tasks[i]!),
      parser: over.parser ?? SCHEMA,
    };
  });
  const answers = async () =>
    new Map([...(over.answers ?? outcomes)].map(([id, o]) => [id, { status: "done", outcome: o }]));
  return { judgmentFor, answers } as unknown as EvalStore;
}

/**
 * Round 1 as the real one is: built for the free-text judge, amended to prose-prefix-1, then bound
 * to the schema judge by a transition, with `label` for each task's annotation and its agreement.
 */
async function roundOne(label: (t: LabelTask) => HumanLabel) {
  const packet = buildPacket({
    runId: "baseline",
    judgeId: judgeId(oldJudge),
    rubric: "v2",
    context: "answer",
    items,
    outcomes,
    at: new Date("2026-10-20T00:00:00Z"),
  });
  await savePacket(packet, repo.root);
  await writeParserAmendment(1, PROSE_PREFIX_PARSER, {
    reason: "test",
    authorizedOn: "2026-10-25",
    root: repo.root,
  });
  await writeJudgeTransition(1, judge, {
    reason: "test",
    authorization: { on: "2026-10-25", scope: "test" },
    root: repo.root,
  });
  for (const t of packet.tasks) await appendLabel(1, label(t), repo.root);
  repo.commit("round 1");
  const record = await writeAgreement(1, { root: repo.root, store: storeOf(packet) });
  repo.commit("round 1 agreement");
  return { packet, record };
}
const failedRound = () => roundOne(allYes);

const restart = async (
  packet: LabelPacket,
  over: Partial<Parameters<typeof restartRound>[0]> = {},
) =>
  restartRound({
    root: repo.root,
    store: storeOf(packet),
    judge,
    items,
    reason: "Every label was yes, so the round measured nothing.",
    authorizedOn: "2026-11-01",
    exposure: { statement: "aggregate-only", answeredOn: "2026-11-01" },
    at: new Date("2026-11-01T00:00:00Z"),
    ...over,
  });

const snapshot = async () => {
  const p = paths();
  const out: Record<string, string> = {};
  for (const file of [p.packet, p.labels, p.agreement, p.agreementMarkdown])
    out[file] = await readFile(file, "utf8");
  return out;
};

/** The round's labels, fresh, following the oracle: a round that passes. */
const freshLabels = async (packet: LabelPacket, round = 2) => {
  for (const t of packet.tasks)
    await appendLabel(
      round,
      { ...oracleLabel(t), labeledAt: "2026-11-02T00:00:00.000Z" },
      repo.root,
    );
};

beforeEach(() => {
  repo = scratchRepo();
  fake.stats.counts = 0;
  fake.stats.generates = 0;
});
afterEach(() => repo.remove());

describe("restarting a failed round's annotations", { timeout: 60_000 }, () => {
  it("creates a distinct round and leaves every file of round 1 unchanged", async () => {
    const { packet } = await failedRound();
    const before = await snapshot();
    const { packet: next, reusedVerdicts } = await restart(packet);
    repo.commit("round 2");
    expect(await snapshot()).toEqual(before);
    expect(next).toMatchObject({
      version: 3,
      round: 2,
      runId: packet.runId,
      judgeId: judgeId(judge), // the bound judge, not the old packet's
      rubric: "v2-schema",
      revises: null,
    });
    expect(next.restarts).toMatchObject({
      round: 1,
      reason: "Every label was yes, so the round measured nothing.",
      authorizedOn: "2026-11-01",
      packetSha256: await fileSha256(paths().packet),
      labelsSha256: await fileSha256(paths().labels),
      agreementSha256: await fileSha256(paths().agreement),
      exposure: { statement: "aggregate-only" },
    });
    expect(reusedVerdicts).toBe(37);
    expect(await readFile(paths(2).packet, "utf8")).toContain('"round": 2');
    await expect(restart(packet)).rejects.toThrow();
  });

  it("keeps the same exact inputs and calibration, in a new order", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    const sorted = (p: LabelPacket) =>
      p.tasks.map((t) => JSON.stringify([t.inputHash, t.itemId, t.calibration])).sort();
    expect(sorted(next)).toEqual(sorted(packet));
    expect(next.tasks.map((t) => t.inputHash)).not.toEqual(packet.tasks.map((t) => t.inputHash));
    for (const t of next.tasks) expect(judgeInputHash(t.input)).toBe(t.inputHash);
    expect(packetProblems(next, [packet])).toEqual([]);
  });

  it("keeps the judge, rubric, policy and context, with no amendment of its own", async () => {
    const { packet } = await failedRound();
    await restart(packet);
    const before = await roundBinding(1, repo.root);
    const after = await roundBinding(2, repo.root);
    expect(after).toMatchObject({
      judgeId: before.judgeId,
      rubric: before.rubric,
      context: before.context,
      parserPolicy: before.parserPolicy,
      amendmentSha256: null,
      transitions: [],
      problems: [],
    });
    await expect(
      writeParserAmendment(2, SCHEMA_PROTOCOL, {
        reason: "",
        authorizedOn: "",
        root: repo.root,
      }),
    ).rejects.toThrow(/keeps the judge and policy/);
  });

  it("previews without writing anything", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet, { dryRun: true });
    expect(next.round).toBe(2);
    expect((await loadRounds(repo.root)).map((r) => r.round)).toEqual([1]);
  });

  it("makes no provider call, from restart through labels to agreement", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    await freshLabels(next);
    repo.commit("round 2");
    await writeAgreement(2, { root: repo.root, store: storeOf(next) });
    expect(fake.stats.counts + fake.stats.generates).toBe(0);
  });

  it.each([
    ["no reason", { reason: "  " }, /needs its reason/],
    ["no labels seen as per item", { exposure: { statement: "per-item", answeredOn: "x" } }, /can't be presented as a blind validation/], // prettier-ignore
    ["another judge", { judge: { ...judge, chat: { ...fake.chat, settings: { other: true } } } }, /keeps round 1's judge/], // prettier-ignore
  ] as const)("refuses %s, and writes nothing", async (_, over, problem) => {
    const { packet } = await failedRound();
    await expect(restart(packet, over as never)).rejects.toThrow(problem);
    expect((await loadRounds(repo.root)).map((r) => r.round)).toEqual([1]);
  });

  it("refuses a round that passed: its annotations stand", async () => {
    const { packet, record } = await roundOne(oracleLabel);
    expect(record.report.passes).toBe(true);
    await expect(restart(packet)).rejects.toThrow(/passed; its annotations stand/);
  });

  it("refuses a round with no verified agreement", async () => {
    const { packet } = await failedRound();
    await writeFile(paths().labels, (await readFile(paths().labels, "utf8")) + "\n");
    repo.commit("an edit");
    await expect(restart(packet)).rejects.toThrow(/agreement isn't usable/);
  });
});

describe("old human labels", { timeout: 60_000 }, () => {
  it("never satisfy the new round: every task needs a fresh annotation", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    expect(next.tasks.every((t) => t.reused === null)).toBe(true);
    const rounds = await loadRounds(repo.root);
    const [first, second] = rounds;
    expect(tasksToLabel(second!)).toHaveLength(next.tasks.length);
    expect(resolveLabels(second!, [first!])).toEqual([]);
    const problems = labelingProblems(second!, [first!], repo.root);
    expect(problems.filter((p) => /has no label/.test(p))).toHaveLength(37);
  });

  it("are refused when copied into the new round's file", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    // The old labels, renamed to the new task ids: the same inputs, not new annotations.
    const old = new Map(packet.tasks.map((t) => [t.inputHash, allYes(t)]));
    for (const t of next.tasks)
      await appendLabel(2, { ...old.get(t.inputHash)!, task: t.id }, repo.root);
    repo.commit("copied labels");
    const [first, second] = await loadRounds(repo.root);
    const problems = labelingProblems(second!, [first!], repo.root);
    expect(problems.filter((p) => /older than the round/.test(p))).toHaveLength(37);
    await expect(writeAgreement(2, { root: repo.root, store: storeOf(next) })).rejects.toThrow(
      /Labels aren't final/,
    );
  });

  it("are refused as reuse in a packet that claims them", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    const claimed = {
      ...next,
      tasks: next.tasks.map((t) => ({ ...t, reused: { round: 1, task: packet.tasks[0]!.id } })),
    };
    expect(packetProblems(claimed, [packet])).toContain(
      "a restarted round can't reuse a human label",
    );
  });

  it("aren't inherited by a later rubric revision either", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    const revised = revisePacket(
      [packet, next],
      { round: 2, packetSha256: "p", agreementSha256: "a" },
      {
        judgeId: "another-judge",
        rubric: "v3",
        context: "answer",
        items,
        outcomes,
        at: new Date("2026-11-03T00:00:00Z"),
      },
    );
    const reused = revised.tasks.flatMap((t) => (t.reused ? [t.reused.round] : []));
    expect(reused.length).toBeGreaterThan(0);
    expect(new Set(reused)).toEqual(new Set([2]));
    const onVoided = {
      ...revised,
      tasks: revised.tasks.map((t) =>
        t.reused
          ? {
              ...t,
              reused: { round: 1, task: packet.tasks.find((p) => p.inputHash === t.inputHash)!.id },
            }
          : t,
      ),
    };
    expect(packetProblems(onVoided, [packet, next]).join()).toMatch(/which was replaced/);
  });
});

describe("verdict reuse", { timeout: 60_000 }, () => {
  it("finds exactly the bound judge's verdicts of exact inputs", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    const binding = await roundBinding(2, repo.root);
    const found = await boundVerdicts(next, binding, storeOf(next));
    expect(found).toMatchObject({ missing: [], otherPolicy: [] });
    expect(found.verdicts.map((v) => v.inputHash).sort()).toEqual(
      next.tasks.map((t) => t.inputHash).sort(),
    );
    const store = storeOf(next);
    await boundVerdicts(next, binding, store);
    for (const [run, item, key, hash] of vi.mocked(store.judgmentFor).mock.calls) {
      expect(run).toBe(next.runId);
      expect(key).toBe(binding.judgeId);
      const task = next.tasks.find((t) => t.inputHash === hash)!;
      expect(item).toBe(verdictItem(task));
    }
  });

  it("is refused when any task has no verdict, since that would need a paid call", async () => {
    const { packet } = await failedRound();
    await expect(restart(packet, { store: storeOf(packet, { without: 3 }) })).rejects.toThrow(
      /1 task\(s\) have none/,
    );
  });

  it("doesn't count another judge's verdicts of the same inputs", async () => {
    const { packet } = await failedRound();
    const store = storeOf(packet, { judgeKey: "another-judge" });
    await expect(restart(packet, { store })).rejects.toThrow(/37 task\(s\) have none/);
  });

  it("doesn't count verdicts its protocol didn't read", async () => {
    const { packet } = await failedRound();
    const parser: VerdictParse = { ...SCHEMA, fingerprint: "an-earlier-version" };
    await expect(restart(packet, { store: storeOf(packet, { parser }) })).rejects.toThrow(
      /37 were read under another policy/,
    );
  });

  it("is refused when a stored answer no longer gives its task's input", async () => {
    const { packet } = await failedRound();
    const real = packet.tasks.find((t) => !t.calibration)!;
    const answers = new Map(outcomes);
    answers.set(real.itemId, outcome("- Something else [S1].", [source("S1", "u", "Passage.")]));
    await expect(restart(packet, { store: storeOf(packet, { answers }) })).rejects.toThrow(
      /stored answer no longer gives its input/,
    );
  });

  it("agreement counts only the stored verdicts of the restarted round's exact inputs", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    await freshLabels(next);
    repo.commit("labels");
    await expect(
      writeAgreement(2, { root: repo.root, store: storeOf(next, { judgeKey: "another" }) }),
    ).rejects.toThrow(/37 task\(s\) have no verdict/);
  });
});

describe("tampering", { timeout: 60_000 }, () => {
  const bound = async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    return { packet, next };
  };
  const problems = async () => (await roundBinding(2, repo.root)).problems;
  const editPacket = async (change: (p: LabelPacket) => void) => {
    const file = paths(2).packet;
    const p = JSON.parse(await readFile(file, "utf8")) as LabelPacket;
    change(p);
    await writeFile(file, JSON.stringify(p, null, 2) + "\n");
  };

  it("notices round 1's files changing after the restart", async () => {
    await bound();
    await writeFile(paths().labels, (await readFile(paths().labels, "utf8")) + "\n");
    expect(await problems()).toContain("round 1's labels changed after the restart");
    await writeFile(paths().agreement, (await readFile(paths().agreement, "utf8")) + " ");
    expect(await problems()).toContain("round 1's agreement changed after the restart");
    await writeFile(paths().packet, (await readFile(paths().packet, "utf8")) + " ");
    expect(await problems()).toContain("round 1's packet changed after the restart");
  });

  it("notices a binding that isn't round 1's", async () => {
    await bound();
    await editPacket((p) => {
      p.restarts!.binding.judgeId = "someone-else";
    });
    expect((await problems()).join()).toMatch(/isn't the one round 1 is bound to/);
    await editPacket((p) => {
      p.restarts!.binding.judgeId = judgeId(judge);
      p.restarts!.binding.parserPolicy.fingerprint = "changed";
    });
    expect((await problems()).join()).toMatch(/isn't the one round 1 is bound to/);
  });

  it("can't change round 1's judge after the restart", async () => {
    await bound();
    await expect(
      writeJudgeTransition(
        1,
        { chat: { ...fake.chat, settings: { other: true } }, rubric: RUBRIC_V2_SCHEMA },
        { reason: "", authorization: { on: "", scope: "" }, root: repo.root },
      ),
    ).rejects.toThrow(/agreement exists/);
    expect(await problems()).toEqual([]);
  });

  it("refuses an exposed round, however the packet was made", async () => {
    await bound();
    await editPacket((p) => {
      p.restarts!.exposure.statement = "per-item";
    });
    expect((await problems()).join()).toMatch(/can't be a blind round/);
  });

  it("notices a changed input, a changed calibration task and a dropped task", async () => {
    const { packet, next } = await bound();
    const withInput = structuredClone(next);
    withInput.tasks[0]!.input.keyPoints[0] = "changed";
    expect(packetProblems(withInput, [packet]).join()).toMatch(/doesn't match its hash/);
    const rehashed = structuredClone(withInput);
    rehashed.tasks[0]!.inputHash = judgeInputHash(rehashed.tasks[0]!.input);
    expect(packetProblems(rehashed, [packet]).join()).toMatch(/aren't round 1's exact inputs/);
    const calibration = structuredClone(next);
    calibration.tasks.find((t) => t.calibration)!.calibration!.sentence = 99;
    expect(packetProblems(calibration, [packet]).join()).toMatch(/exact inputs/);
    const dropped = { ...next, tasks: next.tasks.slice(1) };
    expect(packetProblems(dropped, [packet]).join()).toMatch(/exact inputs/);
  });

  it("notices a packet that's a restart in name only", async () => {
    const { packet, next } = await bound();
    expect(packetProblems({ ...next, version: 2 }, [packet]).join()).toMatch(/restart record/);
    const plain = { ...next };
    delete plain.restarts;
    expect(packetProblems(plain, [packet]).join()).toMatch(/restart record/);
    expect(packetProblems({ ...next, runId: "other" }, [packet]).join()).toMatch(/same run/);
    expect(
      packetProblems({ ...next, revises: { round: 1, packetSha256: "", agreementSha256: "" } }, [
        packet,
      ]).join(),
    ).toMatch(/both restart and revise/);
  });

  it("stops agreement on a broken binding", async () => {
    const { next } = await bound();
    await freshLabels(next);
    await writeFile(paths().labels, (await readFile(paths().labels, "utf8")) + "\n");
    repo.commit("tampered");
    await expect(writeAgreement(2, { root: repo.root, store: storeOf(next) })).rejects.toThrow(
      /judge binding isn't usable/,
    );
  });
});

describe("sealing while fresh labels are pending", { timeout: 60_000 }, () => {
  const candidates = items.map((i) => i.id).sort();
  const sealed = async () => [...(await sealedItems(items, repo.root))].sort();

  it("releases nothing from a failed round, before any restart exists", async () => {
    await failedRound();
    expect(await sealed()).toEqual(candidates);
  });

  it("keeps every task sealed while the restarted round waits for labels", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    repo.commit("round 2");
    expect(await sealed()).toEqual(candidates);
    for (const t of next.tasks.slice(0, 20))
      await appendLabel(2, { ...oracleLabel(t), labeledAt: "2026-11-02T00:00:00.000Z" }, repo.root);
    repo.commit("partial labels");
    expect(await sealed()).toEqual(candidates);
    for (const t of next.tasks.slice(20))
      await appendLabel(2, { ...oracleLabel(t), labeledAt: "2026-11-02T00:00:00.000Z" }, repo.root);
    expect(await sealed()).toEqual(candidates); // complete, not committed
  });

  it("releases the real tasks once the fresh labels are committed", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    await freshLabels(next);
    repo.commit("round 2 labels");
    const real = next.tasks.filter((t) => !t.calibration).map((t) => t.itemId);
    expect(await sealed()).toEqual(candidates.filter((id) => !real.includes(id)));
  });

  it("keeps them sealed if the restarted round fails too", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    for (const t of next.tasks)
      await appendLabel(2, { ...allYes(t), labeledAt: "2026-11-02T00:00:00.000Z" }, repo.root);
    repo.commit("round 2 labels");
    await writeAgreement(2, { root: repo.root, store: storeOf(next) });
    repo.commit("a failed round 2");
    expect(await sealed()).toEqual(candidates);
  });

  it("can't be released through a replaced round, even one recorded as passing", async () => {
    const { packet } = await failedRound();
    await restart(packet);
    const record = JSON.parse(await readFile(paths().agreement, "utf8")) as {
      report: { passes: boolean };
    };
    record.report.passes = true;
    await writeFile(paths().agreement, JSON.stringify(record, null, 2) + "\n");
    repo.commit("tampered");
    expect(await sealed()).toEqual(candidates);
  });
});

describe("validation gates", { timeout: 60_000 }, () => {
  const run = {
    subset: "smoke",
    config: "baseline",
    repetitions: [1, 2, 3],
    judging: true,
    devOnly: true,
    includesTest: false,
    final: false,
  };

  it("stay closed while the restarted round has no agreement", async () => {
    const { packet } = await failedRound();
    await restart(packet);
    repo.commit("round 2");
    const validated = await validatedJudge(repo.root);
    expect(validated.judgeId).toBeNull();
    expect(validated.reason).toMatch(/round 2 has no agreement report/);
    expect(() => assertJudgingAllowed({ ...run, judgeId: judgeId(judge), validated })).toThrow(
      /waits for a passed judge validation/,
    );
  });

  it("read the latest round: an earlier round can't stand in for it", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    for (const t of next.tasks)
      await appendLabel(2, { ...allYes(t), labeledAt: "2026-11-02T00:00:00.000Z" }, repo.root);
    repo.commit("round 2 labels");
    await writeAgreement(2, { root: repo.root, store: storeOf(next) });
    repo.commit("round 2 agreement");
    const validated = await validatedJudge(repo.root);
    expect(validated.judgeId).toBeNull();
    expect(validated.reason).toMatch(/round 2 .* failed/);
  });

  it("open only when the restarted round passes, for that round's binding", async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    await freshLabels(next);
    repo.commit("round 2 labels");
    const record = await writeAgreement(2, { root: repo.root, store: storeOf(next) });
    repo.commit("round 2 agreement");
    expect(record).toMatchObject({
      schema: 3,
      round: 2,
      judgeId: judgeId(judge),
      rubric: "v2-schema",
      parserPolicy: { id: "verdict-schema-1", amendmentSha256: null },
      judgeTransitions: [], // round 1's chain is kept in its restart binding
      annotationRestart: { round: 1, exposure: { statement: "aggregate-only" } },
      labelFiles: [{ round: 2 }],
    });
    expect(record.report.passes).toBe(true);
    expect((await verifyAgreement(2, repo.root)).problems).toEqual([]);
    expect((await verifyAgreement(1, repo.root)).problems).toEqual([]);
    expect(await validatedJudge(repo.root)).toMatchObject({
      judgeId: judgeId(judge),
      rubric: "v2-schema",
      parserPolicy: "verdict-schema-1",
      round: 2,
      reason: null,
    });
  });
});

describe("agreement on a restarted round", { timeout: 60_000 }, () => {
  const scenario = async () => {
    const { packet } = await failedRound();
    const { packet: next } = await restart(packet);
    return next;
  };

  it("refuses missing labels", async () => {
    const next = await scenario();
    for (const t of next.tasks.slice(1))
      await appendLabel(2, { ...oracleLabel(t), labeledAt: "2026-11-02T00:00:00.000Z" }, repo.root);
    repo.commit("all but one");
    await expect(writeAgreement(2, { root: repo.root, store: storeOf(next) })).rejects.toThrow(
      /has no label/,
    );
  });

  it("refuses uncommitted labels", async () => {
    const next = await scenario();
    repo.commit("round 2");
    await freshLabels(next);
    await expect(writeAgreement(2, { root: repo.root, store: storeOf(next) })).rejects.toThrow(
      /commit .*labels\.jsonl/,
    );
  });

  it("applies the thresholds to each kind apart, and counts each kind's negatives apart", async () => {
    const next = await scenario();
    // Key points follow the oracle; enough sentences disagree to fall under 85% on their own.
    const tasks = next.tasks.slice();
    let flipped = 0;
    const total = tasks.reduce((n, t) => n + t.input.sentences.length, 0);
    for (const t of tasks) {
      const label = { ...oracleLabel(t), labeledAt: "2026-11-02T00:00:00.000Z" };
      label.sentences = label.sentences.map((s) => {
        if (flipped < Math.ceil(total * 0.2)) {
          flipped++;
          return !s;
        }
        return s;
      });
      await appendLabel(2, label, repo.root);
    }
    repo.commit("labels");
    const { report } = await writeAgreement(2, { root: repo.root, store: storeOf(next) });
    expect(report.keyPoints.agreement).toBe(1);
    expect(report.sentences.agreement).toBeLessThan(0.85);
    expect(report.passes).toBe(false);
  });

  it("fails on too few negatives, however high the agreement", async () => {
    const next = await scenario();
    for (const t of next.tasks)
      await appendLabel(2, { ...allYes(t), labeledAt: "2026-11-02T00:00:00.000Z" }, repo.root);
    repo.commit("labels");
    const { report } = await writeAgreement(2, { root: repo.root, store: storeOf(next) });
    expect(report.passes).toBe(false);
    expect(report.problems.join()).toMatch(/only 0 human "no" labels for key points/);
    expect(report.problems.join()).toMatch(/only 0 human "no" labels for sentences/);
  });
});
