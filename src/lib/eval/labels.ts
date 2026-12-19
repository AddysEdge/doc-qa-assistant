import type { AnswerOutcome } from "../answer/answer";
import { canonicalJson, isAnswerable, sha256, type EvalItem, type ItemType } from "./dataset";
import { judgeInputFor, judgeInputHash, type JudgeInput, type Rubric } from "./judge";
import type { JudgeVerdict } from "./metrics";

// SPEC §5.4: the maintainer labels at least 25 items blind, before seeing any judge output.
//
// Real answers are mostly correct and supported, which would leave few "no" decisions and make
// agreement and kappa meaningless. So the packet adds calibration tasks: a real answer with one
// key point borrowed from another item and one sentence shown with a passage from another item.
// Both are probably "no", but the maintainer labels them blind like the rest, and that label is the truth.
//
// Validation runs in rounds (eval/labels/round-N/), and no round's files are rewritten. If a
// round fails, the rubric is revised and the next round revalidates it on the same real tasks
// plus REVALIDATION_TASKS new ones, with the same calibration tasks. A label is reused only for a
// task whose input is identical, so the maintainer labels only the new tasks, blind.
//
// An annotation restart is a different thing: the rubric and judge stood, but a round's human
// annotations can't be used. The next round then shows the same inputs in a new order, for the
// same judge, and every task is labeled afresh. Its verdicts are the same stored ones, found by
// the exact input and judge; the replaced round's labels never count again, under any path.

export const VALIDATION_MIX: Partial<Record<ItemType, number>> = {
  single_fact: 9,
  synthesis: 8,
  procedural: 8,
};
export const CALIBRATION_TASKS = 12;
/** The new real tasks a revalidation adds, so a revised rubric isn't tuned to the old ones. */
export const REVALIDATION_MIX: Partial<Record<ItemType, number>> = {
  single_fact: 4,
  synthesis: 3,
  procedural: 3,
};
export const REVALIDATION_TASKS = 10;
/** Below this many human "no" labels for a decision kind, agreement isn't trusted. */
export const MIN_NEGATIVES = 8;
export const AGREEMENT_THRESHOLD = 0.85;

export interface LabelTask {
  id: string;
  itemId: string;
  /** Set for calibration tasks; never shown while labeling. */
  calibration: { keyPointFrom: string; sentence: number; passageFrom: string } | null;
  input: JudgeInput;
  /** judgeInputHash(input). A label or a verdict counts for this task only if it names it. */
  inputHash: string;
  /** Where this exact input was labeled in an earlier round; that label is reused. */
  reused: { round: number; task: string } | null;
}

/** What was known, when a round was restarted, about what the labeler has already seen. */
export interface AnnotationExposure {
  /**
   * the maintainer's own answer: "aggregate-only" when only the replaced round's aggregate report was
   * seen, "per-item" when any per-item judge decision or calibration identity was. A restart
   * can't undo an exposure, so it's recorded, and only the first can be presented as blind.
   */
  statement: "aggregate-only" | "per-item";
  answeredOn: string;
}

/** The judge a restarted round keeps: the replaced round's effective binding, unchanged. */
export interface RestartBinding {
  judgeId: string;
  rubric: string;
  context: Rubric["context"];
  parserPolicy: { id: string; fingerprint: string };
}

/** Why a round replaces an earlier round's annotations, and exactly what it replaces. */
export interface AnnotationRestart {
  round: number;
  reason: string;
  authorizedOn: string;
  /** The replaced round's files, by sha256. They stay as they are, and must stay so. */
  packetSha256: string;
  labelsSha256: string;
  agreementSha256: string;
  binding: RestartBinding;
  exposure: AnnotationExposure;
}

export interface LabelPacket {
  /** 3 is an annotation restart (`restarts` set); 2 is every other round. */
  version: 2 | 3;
  /** Rounds are numbered from 1. */
  round: number;
  createdAt: string;
  /** The Phase A run whose stored answers the tasks show. */
  runId: string;
  judgeId: string;
  rubric: string;
  /** From round 2: the failed round this one revalidates, by the sha256 of its files. */
  revises: { round: number; packetSha256: string; agreementSha256: string } | null;
  /** Set on an annotation restart: the round whose human annotations this one replaces. */
  restarts?: AnnotationRestart;
  tasks: LabelTask[];
}

export interface HumanLabel {
  task: string;
  /** The hash of the input that was shown. A label counts only for a task with that input. */
  inputHash: string;
  key_points: boolean[];
  sentences: boolean[];
  labeledAt: string;
}

function seeded(seedHex: string) {
  let a = Number.parseInt(seedHex.slice(0, 8), 16) >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle<T>(values: T[], random: () => number): T[] {
  const out = [...values];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [out[i], out[j]] = [out[j]!, out[i]!];
  }
  return out;
}

const labelTask = (
  itemId: string,
  input: JudgeInput,
  calibration: LabelTask["calibration"] = null,
  reused: LabelTask["reused"] = null,
): LabelTask => ({ id: "", itemId, calibration, input, inputHash: judgeInputHash(input), reused });

/** Answered answerable items with at least one sentence: the only ones a task can show. */
const labelable = (items: EvalItem[], outcomes: Map<string, AnswerOutcome>) =>
  items.filter((i) => {
    const o = outcomes.get(i.id);
    return (
      isAnswerable(i.type) &&
      o?.kind === "answer" &&
      judgeInputFor(i, o, { context: "sentences" }).sentences.length > 0
    );
  });

/** Up to `mix` items of each type, then any type to reach `total` if a type runs short. */
function pickMix(
  pool: EvalItem[],
  mix: Partial<Record<ItemType, number>>,
  total: number,
  random: () => number,
): EvalItem[] {
  const shuffled = shuffle(pool, random);
  const picked: EvalItem[] = [];
  for (const [type, count] of Object.entries(mix) as [ItemType, number][]) {
    picked.push(...shuffled.filter((i) => i.type === type).slice(0, count));
  }
  for (const item of shuffled) {
    if (picked.length >= total) break;
    if (!picked.includes(item)) picked.push(item);
  }
  return picked.slice(0, total);
}

const numbered = (tasks: LabelTask[], random: () => number) =>
  shuffle(tasks, random).map((t, i) => ({ ...t, id: `t${String(i + 1).padStart(2, "0")}` }));

export interface PacketSource {
  runId: string;
  judgeId: string;
  rubric: string;
  /**
   * The rubric's context: what the tasks show, the judge and the maintainer alike. Defaults to v1's
   * (sentences only); v2's adds the complete served answer, code blocks included.
   */
  context?: Rubric["context"];
  /** Dev items; tasks come only from these. */
  items: EvalItem[];
  outcomes: Map<string, AnswerOutcome>;
  at: Date;
}

/**
 * Round 1's blind packet from one run's answers: real tasks by VALIDATION_MIX, then calibration
 * tasks from other answered items, all shuffled together. Deterministic per run.
 */
export function buildPacket(source: PacketSource): LabelPacket {
  const { runId, outcomes } = source;
  const context = { context: source.context ?? "sentences" } as const;
  const random = seeded(sha256(`labels:${runId}`));
  const answered = labelable(source.items, outcomes);
  const real: LabelTask[] = [];
  for (const [type, count] of Object.entries(VALIDATION_MIX) as [ItemType, number][]) {
    const pool = shuffle(
      answered.filter((i) => i.type === type),
      random,
    );
    if (pool.length < count)
      throw new Error(`Only ${pool.length} answered ${type} items; need ${count}`);
    for (const item of pool.slice(0, count)) {
      real.push(labelTask(item.id, judgeInputFor(item, outcomes.get(item.id)!, context)));
    }
  }
  const used = new Set(real.map((t) => t.itemId));
  const spare = shuffle(
    answered.filter((i) => !used.has(i.id)),
    random,
  );
  if (spare.length < CALIBRATION_TASKS + 1) {
    throw new Error(
      `Only ${spare.length} spare answered items for ${CALIBRATION_TASKS} calibration tasks`,
    );
  }
  const calibration = spare.slice(0, CALIBRATION_TASKS).map((item, n): LabelTask => {
    const donor = spare[(n + 1) % spare.length]!;
    const base = judgeInputFor(item, outcomes.get(item.id)!, context);
    const donorPassages = outcomes.get(donor.id)!.sources;
    const sentence = Math.floor(random() * base.sentences.length);
    // A passage from the donor's sources that this sentence doesn't already cite.
    const cited = new Set(base.sentences[sentence]!.passages.map((p) => p.content));
    const passage = donorPassages.find((s) => !cited.has(s.content)) ?? donorPassages[0]!;
    return labelTask(
      item.id,
      {
        ...base,
        keyPoints: [...base.keyPoints, donor.expected_key_points[0]!],
        sentences: base.sentences.map((s, i) =>
          i === sentence
            ? { ...s, passages: [{ id: s.passages[0]?.id ?? "S1", content: passage.content }] }
            : s,
        ),
      },
      { keyPointFrom: donor.id, sentence, passageFrom: donor.id },
    );
  });
  return {
    version: 2,
    round: 1,
    createdAt: source.at.toISOString(),
    runId,
    judgeId: source.judgeId,
    rubric: source.rubric,
    revises: null,
    tasks: numbered([...real, ...calibration], random),
  };
}

/** Every item the rounds show, or borrow a key point or passage from. */
const referencedItems = (packets: LabelPacket[]) =>
  new Set(
    packets.flatMap((p) =>
      p.tasks.flatMap((t) => [
        t.itemId,
        ...(t.calibration ? [t.calibration.keyPointFrom, t.calibration.passageFrom] : []),
      ]),
    ),
  );

/** The rounds whose human annotations a later round replaced: their labels never count again. */
export const voidedRounds = (packets: LabelPacket[]) =>
  new Set(packets.flatMap((p) => (p.restarts ? [p.restarts.round] : [])));

/**
 * Where each input's label lives: the round and task where it was first labeled. A round whose
 * annotations were replaced is skipped, so its labels are never inherited.
 */
function labelOrigins(packets: LabelPacket[]) {
  const origins = new Map<string, { round: number; task: string }>();
  const voided = voidedRounds(packets);
  for (const p of packets) {
    if (voided.has(p.round)) continue;
    for (const t of p.tasks) {
      if (!origins.has(t.inputHash))
        origins.set(t.inputHash, t.reused ?? { round: p.round, task: t.id });
    }
  }
  return origins;
}

/**
 * The round after a failed one, for a revised rubric (SPEC §5.4): the previous round's real
 * tasks, rebuilt from the same stored answers; its calibration tasks as they were; and
 * REVALIDATION_TASKS new real tasks from items no earlier round showed or borrowed from. A task
 * reuses an earlier label only when its input is identical; any other task is labeled anew.
 */
export function revisePacket(
  previous: LabelPacket[],
  revises: NonNullable<LabelPacket["revises"]>,
  source: Omit<PacketSource, "runId">,
): LabelPacket {
  const last = previous.at(-1);
  if (!last || revises.round !== last.round)
    throw new Error("A revision follows the latest round.");
  if (source.rubric === last.rubric || source.judgeId === last.judgeId) {
    throw new Error(
      `Round ${last.round} used rubric ${last.rubric}: revise the rubric (a new version) before revalidating.`,
    );
  }
  const { outcomes } = source;
  const context = { context: source.context ?? "sentences" } as const;
  // Calibration tasks carry over as they were, so they must already be in this rubric's context.
  const shown = (input: JudgeInput) => (typeof input.answer === "string" ? "answer" : "sentences");
  if (last.tasks.some((t) => t.calibration && shown(t.input) !== context.context))
    throw new Error(
      `Round ${last.round}'s tasks show the ${shown(last.tasks[0]!.input)} context and this rubric shows ` +
        `the ${context.context} context: its calibration tasks can't carry over.`,
    );
  const byId = new Map(source.items.map((i) => [i.id, i]));
  const origins = labelOrigins(previous);
  const reuse = (input: JudgeInput) => origins.get(judgeInputHash(input)) ?? null;
  const tasks: LabelTask[] = last.tasks.map((t) => {
    if (t.calibration) return labelTask(t.itemId, t.input, t.calibration, reuse(t.input));
    const item = byId.get(t.itemId);
    const outcome = outcomes.get(t.itemId);
    if (!item || outcome?.kind !== "answer")
      throw new Error(`${t.itemId} no longer has its stored answer in run ${last.runId}`);
    const input = judgeInputFor(item, outcome, context);
    return labelTask(t.itemId, input, null, reuse(input));
  });
  const random = seeded(sha256(`labels:${last.runId}:round-${last.round + 1}`));
  const referenced = referencedItems(previous);
  const fresh = pickMix(
    labelable(source.items, outcomes).filter((i) => !referenced.has(i.id)),
    REVALIDATION_MIX,
    REVALIDATION_TASKS,
    random,
  );
  if (fresh.length < REVALIDATION_TASKS) {
    throw new Error(
      `Only ${fresh.length} answered items that no round has used; revalidation needs ${REVALIDATION_TASKS}`,
    );
  }
  for (const item of fresh) {
    tasks.push(labelTask(item.id, judgeInputFor(item, outcomes.get(item.id)!, context)));
  }
  return {
    version: 2,
    round: last.round + 1,
    createdAt: source.at.toISOString(),
    runId: last.runId,
    judgeId: source.judgeId,
    rubric: source.rubric,
    revises,
    tasks: numbered(tasks, random),
  };
}

/**
 * The round that replaces the latest round's human annotations (SPEC §5.4): the same tasks, with
 * the same exact inputs and calibration assignments, in a new order under new task ids, for the
 * same judge. No task reuses a label: `reused` is null on every one, so every task needs a fresh
 * annotation, and the stored verdicts of those exact inputs are what agreement compares them with.
 */
export function restartPacket(
  previous: LabelPacket[],
  restarts: AnnotationRestart,
  at: Date,
): LabelPacket {
  const last = previous.at(-1);
  if (!last || restarts.round !== last.round)
    throw new Error("A restart follows the latest round.");
  const random = seeded(sha256(`labels:${last.runId}:restart-${last.round + 1}`));
  return {
    version: 3,
    round: last.round + 1,
    createdAt: at.toISOString(),
    runId: last.runId,
    judgeId: restarts.binding.judgeId,
    rubric: restarts.binding.rubric,
    revises: null,
    restarts,
    tasks: numbered(
      last.tasks.map((t) => labelTask(t.itemId, t.input, t.calibration)),
      random,
    ),
  };
}

/** What makes a restart a restart: the same inputs, the same judge, and no inherited label. */
function restartProblems(packet: LabelPacket, last: LabelPacket): string[] {
  const restart = packet.restarts!;
  const problems: string[] = [];
  if (restart.round !== last.round)
    problems.push(`round ${packet.round} must restart round ${last.round}`);
  if (packet.revises) problems.push(`round ${packet.round} can't both restart and revise`);
  if (packet.judgeId !== restart.binding.judgeId || packet.rubric !== restart.binding.rubric)
    problems.push(`round ${packet.round} names another judge than its restart binding`);
  if (packet.runId !== last.runId) problems.push("a restart must show the same run's answers");
  if (packet.tasks.some((t) => t.reused))
    problems.push("a restarted round can't reuse a human label");
  const assignments = (p: LabelPacket) =>
    p.tasks.map((t) => canonicalJson([t.inputHash, t.itemId, t.calibration])).sort();
  if (canonicalJson(assignments(packet)) !== canonicalJson(assignments(last)))
    problems.push(`round ${packet.round}'s tasks aren't round ${last.round}'s exact inputs`);
  return problems;
}

/**
 * What makes a packet a valid round: inputs that match their hashes and enough real and
 * calibration tasks; for a revalidation, a revised rubric, every earlier real task and calibration
 * input, REVALIDATION_TASKS real tasks no earlier round used, and reuse only of identical inputs
 * from a round whose annotations stand; for a restart, restartProblems.
 * `previous` holds the earlier rounds' packets, oldest first.
 */
export function packetProblems(packet: LabelPacket, previous: LabelPacket[]): string[] {
  const problems: string[] = [];
  if (packet.version !== 2 && packet.version !== 3)
    problems.push(`packet version ${String(packet.version)} isn't 2 or 3`);
  if ((packet.version === 3) !== Boolean(packet.restarts))
    problems.push(`packet version ${packet.version} doesn't match its restart record`);
  const real = packet.tasks.filter((t) => !t.calibration);
  const calibration = packet.tasks.filter((t) => t.calibration);
  for (const t of packet.tasks) {
    if (t.inputHash !== judgeInputHash(t.input))
      problems.push(`${t.id}'s input doesn't match its hash`);
  }
  if (new Set(packet.tasks.map((t) => t.id)).size !== packet.tasks.length)
    problems.push("task ids repeat");
  const minimum = Object.values(VALIDATION_MIX).reduce((a, b) => a + b, 0);
  if (real.length < minimum) problems.push(`${real.length} real tasks; need at least ${minimum}`);
  if (calibration.length < CALIBRATION_TASKS)
    problems.push(`${calibration.length} calibration tasks; need ${CALIBRATION_TASKS}`);
  const last = previous.at(-1);
  if (packet.round !== (last?.round ?? 0) + 1)
    problems.push(`round ${packet.round} is out of order`);
  if (!last) {
    if (packet.revises || packet.tasks.some((t) => t.reused))
      problems.push("round 1 can't revise or reuse anything");
    return problems;
  }
  if (packet.restarts) return [...problems, ...restartProblems(packet, last)];
  if (packet.revises?.round !== last.round)
    problems.push(`round ${packet.round} must revise round ${last.round}`);
  if (packet.rubric === last.rubric || packet.judgeId === last.judgeId)
    problems.push(`round ${packet.round} keeps round ${last.round}'s rubric (${last.rubric})`);
  if (packet.runId !== last.runId) problems.push("a revalidation must show the same run's answers");
  const realItems = new Set(real.map((t) => t.itemId));
  for (const t of last.tasks.filter((t) => !t.calibration)) {
    if (!realItems.has(t.itemId))
      problems.push(`round ${last.round}'s real task on ${t.itemId} is missing`);
  }
  const calibrationInputs = new Set(calibration.map((t) => t.inputHash));
  for (const t of last.tasks.filter((t) => t.calibration)) {
    if (!calibrationInputs.has(t.inputHash))
      problems.push(`round ${last.round}'s calibration task ${t.id} is missing`);
  }
  const earlier = referencedItems(previous);
  const fresh = real.filter((t) => !earlier.has(t.itemId)).length;
  if (fresh < REVALIDATION_TASKS)
    problems.push(`${fresh} new real tasks; a revalidation needs ${REVALIDATION_TASKS}`);
  const tasks = new Map(previous.flatMap((p) => p.tasks.map((t) => [`${p.round}/${t.id}`, t])));
  const voided = voidedRounds(previous);
  for (const t of packet.tasks.filter((t) => t.reused)) {
    const origin = tasks.get(`${t.reused!.round}/${t.reused!.task}`);
    if (origin?.inputHash !== t.inputHash || origin.reused)
      problems.push(`${t.id} reuses a label from a different input`);
    if (voided.has(t.reused!.round))
      problems.push(`${t.id} reuses a label from round ${t.reused!.round}, which was replaced`);
  }
  return problems;
}

// Shown text is data: control characters a terminal could act on are shown as escapes.
const printable = (text: string) =>
  text.replace(
    /[\u0000-\u0008\u000b-\u001f\u007f-\u009f]/g,
    (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`,
  );

/**
 * What labeling shows for a task: exactly its grading input, as the judge gets it (under v2, the
 * complete served answer, code blocks included, then each sentence with its own cited passages).
 * Never its calibration origin, and never a verdict.
 */
export function labelingView(task: LabelTask) {
  const { input } = task;
  return {
    question: printable(input.question),
    answer: typeof input.answer === "string" ? printable(input.answer) : null,
    keyPoints: input.keyPoints.map(printable),
    sentences: input.sentences.map((s) => ({
      text: printable(s.text),
      passages: s.passages.map((p) => ({ id: p.id, content: printable(p.content) })),
    })),
  };
}

export interface KindStats {
  n: number;
  agreement: number | null;
  kappa: number | null;
  humanNo: number;
  judgeNo: number;
}

/** Percent agreement and Cohen's kappa for paired yes/no decisions. */
export function agreementStats(pairs: [human: boolean, judge: boolean][]): KindStats {
  const n = pairs.length;
  const agree = pairs.filter(([h, j]) => h === j).length;
  const humanYes = pairs.filter(([h]) => h).length;
  const judgeYes = pairs.filter(([, j]) => j).length;
  const po = n ? agree / n : null;
  const pe = n
    ? (humanYes / n) * (judgeYes / n) + ((n - humanYes) / n) * ((n - judgeYes) / n)
    : null;
  const kappa = po === null || pe === null || pe === 1 ? null : (po - pe) / (1 - pe);
  return { n, agreement: po, kappa, humanNo: n - humanYes, judgeNo: n - judgeYes };
}

export interface AgreementReport {
  round: number;
  rubric: string;
  tasks: number;
  calibrationTasks: number;
  keyPoints: KindStats;
  sentences: KindStats;
  pooled: KindStats;
  passes: boolean;
  problems: string[];
}

/**
 * Compares the maintainer's labels with the judge's verdicts on the same inputs (SPEC §5.4). A label
 * counts only for the exact input it names, and a verdict only under the rubric the round is
 * bound to (the packet's, or its latest judge transition's); any gap is a problem, and a report
 * with a problem never passes. `labels` are keyed to this packet's task ids, reused ones included.
 * `previous` holds the earlier rounds' packets, oldest first.
 */
export function agreementReport(
  packet: LabelPacket,
  labels: HumanLabel[],
  verdicts: Map<string, JudgeVerdict>,
  previous: LabelPacket[] = [],
  rubric: string = packet.rubric,
): AgreementReport {
  const problems = packetProblems(packet, previous);
  const byTask = new Map<string, HumanLabel>();
  for (const l of labels) if (!byTask.has(l.task)) byTask.set(l.task, l);
  const keyPoints: [boolean, boolean][] = [];
  const sentences: [boolean, boolean][] = [];
  for (const task of packet.tasks) {
    const label = byTask.get(task.id);
    const verdict = verdicts.get(task.id);
    if (!label) problems.push(`${task.id} has no human label`);
    if (!verdict) problems.push(`${task.id} has no judge verdict`);
    if (!label || !verdict) continue;
    if (label.inputHash !== task.inputHash || task.inputHash !== judgeInputHash(task.input)) {
      problems.push(`${task.id}'s label is for a different input`);
      continue;
    }
    if (verdict.rubric !== rubric) {
      problems.push(`${task.id}'s verdict is under rubric ${verdict.rubric}, not ${rubric}`);
      continue;
    }
    if (
      label.key_points.length !== task.input.keyPoints.length ||
      label.sentences.length !== task.input.sentences.length ||
      verdict.key_points.length !== task.input.keyPoints.length ||
      verdict.sentences.length !== task.input.sentences.length
    ) {
      problems.push(`${task.id}'s label or verdict doesn't match the task's decisions`);
      continue;
    }
    label.key_points.forEach((h, i) => keyPoints.push([h, verdict.key_points[i]!.present]));
    label.sentences.forEach((h, i) => sentences.push([h, verdict.sentences[i]!.supported]));
  }
  const kp = agreementStats(keyPoints);
  const st = agreementStats(sentences);
  for (const [name, stats] of [
    ["key points", kp],
    ["sentences", st],
  ] as const) {
    if (stats.humanNo < MIN_NEGATIVES) {
      problems.push(
        `only ${stats.humanNo} human "no" labels for ${name} (need ${MIN_NEGATIVES}): add calibration tasks`,
      );
    }
  }
  const passes =
    problems.length === 0 &&
    (kp.agreement ?? 0) >= AGREEMENT_THRESHOLD &&
    (st.agreement ?? 0) >= AGREEMENT_THRESHOLD;
  return {
    round: packet.round,
    rubric,
    tasks: packet.tasks.length,
    calibrationTasks: packet.tasks.filter((t) => t.calibration).length,
    keyPoints: kp,
    sentences: st,
    pooled: agreementStats([...keyPoints, ...sentences]),
    passes,
    problems,
  };
}
