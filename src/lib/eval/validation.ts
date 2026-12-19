import { existsSync } from "node:fs";
import { readdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import type { Pool } from "pg";
import type { AnswerOutcome } from "../answer/answer";
import type { ModelPricing } from "../cost/pricing";
import type { ChatOperation } from "../llm/chat";
import type { Budget } from "../cost/spend-guard";
import { canonicalJson, sha256, type EvalItem } from "./dataset";
import { identityHash } from "./identity";
import {
  buildJudgeMessage,
  judgeAnswer,
  judgeId,
  judgeIdentity,
  judgeInputFor,
  judgeInputHash,
  JudgeError,
  judgeMetadataOf,
  judgeParser,
  PARSER_POLICIES,
  parserPolicyIdentity,
  STRICT_PARSER,
  type Judge,
  type JudgeIdentity,
  type JudgeReply,
  type ParsePath,
  type ParserPolicy,
  type Rubric,
  type VerdictParse,
} from "./judge";
import {
  committedFile,
  fileSha256,
  uncommitted,
  labelingProblems,
  loadRounds,
  resolveLabels,
  roundPaths,
  savePacket,
  type RoundFiles,
} from "./label-files";
import {
  agreementReport,
  AGREEMENT_THRESHOLD,
  buildPacket,
  MIN_NEGATIVES,
  packetProblems,
  restartPacket,
  revisePacket,
  type AgreementReport,
  type AnnotationExposure,
  type AnnotationRestart,
  type KindStats,
  type LabelPacket,
  type LabelTask,
} from "./labels";
import { judgeKey, WorkLeases } from "./leases";
import type { JudgeVerdict } from "./metrics";
import type { EvalStore } from "./store";

// Judge validation rounds (SPEC §5.4), end to end: the packet, calibration verdicts, the
// agreement record, and the check every later step makes before trusting the judge.

/** Where a task's verdict is stored: real tasks are the Phase A item's own judgment. */
export const verdictItem = (t: LabelTask) => (t.calibration ? `calibration:${t.itemId}` : t.itemId);

async function doneOutcomes(store: EvalStore, runId: string) {
  const outcomes = new Map<string, AnswerOutcome>();
  for (const [id, a] of await store.answers(runId))
    if (a.status === "done" && a.outcome) outcomes.set(id, a.outcome);
  return outcomes;
}

/** Round 1, from Phase A: the baseline's first repetition, never a final-test run. */
export async function prepareRound(opts: {
  root?: string;
  store: EvalStore;
  runId: string;
  judge: Judge;
  items: EvalItem[];
  at?: Date;
}): Promise<LabelPacket> {
  const root = opts.root ?? ".";
  if ((await loadRounds(root)).length)
    throw new Error("Round 1 already exists; after a failed round, use revise.");
  const identity = await opts.store.runIdentity(opts.runId);
  if (identity?.config.name !== "baseline" || identity.repetition !== 1 || identity.final)
    throw new Error(`Run ${opts.runId} isn't Phase A (the baseline's first repetition).`);
  const packet = buildPacket({
    runId: opts.runId,
    judgeId: judgeId(opts.judge),
    rubric: opts.judge.rubric.version,
    context: opts.judge.rubric.context,
    items: opts.items.filter((i) => i.split === "dev"),
    outcomes: await doneOutcomes(opts.store, opts.runId),
    at: opts.at ?? new Date(),
  });
  await savePacket(packet, root);
  return packet;
}

/**
 * The next round, after the latest one failed: same Phase A answers, a revised rubric, the
 * previous tasks plus new ones (see revisePacket). The failed round's files stay as they are.
 */
export async function reviseRound(opts: {
  root?: string;
  store: EvalStore;
  judge: Judge;
  items: EvalItem[];
  at?: Date;
}): Promise<LabelPacket> {
  const root = opts.root ?? ".";
  const rounds = await loadRounds(root);
  const last = rounds.at(-1);
  if (!last) throw new Error("No round to revise: run prepare first.");
  const checked = await verifyAgreement(last.round, root);
  if (checked.problems.length)
    throw new Error(`Round ${last.round}'s agreement isn't usable: ${checked.problems.join("; ")}`);
  if (checked.record!.report.passes)
    throw new Error(`Round ${last.round} passed; there is nothing to revalidate.`);
  // The judge that failed is the one the round was bound to, which may not be its packet's.
  const failed = await roundBinding(last.round, root);
  if (judgeId(opts.judge) === failed.judgeId || opts.judge.rubric.version === failed.rubric)
    throw new Error(
      `Round ${last.round} used rubric ${failed.rubric}: revise the rubric (a new version) before revalidating.`,
    );
  const packet = revisePacket(
    rounds.map((r) => r.packet),
    {
      round: last.round,
      packetSha256: (await fileSha256(roundPaths(last.round, root).packet))!,
      agreementSha256: checked.sha256!,
    },
    {
      judgeId: judgeId(opts.judge),
      rubric: opts.judge.rubric.version,
      context: opts.judge.rubric.context,
      items: opts.items.filter((i) => i.split === "dev"),
      outcomes: await doneOutcomes(opts.store, last.packet.runId),
      at: opts.at ?? new Date(),
    },
  );
  await savePacket(packet, root);
  return packet;
}

/**
 * Why a calibration-judging invocation can't run with this ceiling, or null. A paid judge needs
 * an explicit ceiling on its generation and token-count calls (--max-generation-calls N).
 */
export function judgeCeilingProblem(
  billing: "free" | "paid",
  ceiling: number | undefined,
): string | null {
  if (ceiling !== undefined && (!Number.isInteger(ceiling) || ceiling < 1))
    return "--max-generation-calls must be a whole number, 1 or more";
  if (billing === "paid" && ceiling === undefined)
    return "the judge's provider bills every call: add --max-generation-calls N, the ceiling on its generation and token-count calls";
  return null;
}

/** A round's calibration tasks with no finished verdict of their exact input yet. Calls nothing. */
export async function pendingCalibration(
  packet: LabelPacket,
  store: EvalStore,
  judgeKey: string,
): Promise<LabelTask[]> {
  const pending: LabelTask[] = [];
  for (const task of packet.tasks.filter((t) => t.calibration)) {
    const judgment = await store.judgmentFor(
      packet.runId,
      verdictItem(task),
      judgeKey,
      task.inputHash,
    );
    if (judgment?.status !== "done") pending.push(task);
  }
  return pending;
}

/**
 * The judge's verdicts on a round's calibration tasks (real tasks are judged in Phase A). Each is
 * claimed first, so two processes never judge the same one, and saved against its input. It
 * reports counts only: no verdict reaches the output before the labels are committed.
 *
 * `refusalFor` is the invocation's dispatch gate (its ceilings and paid stop): a task whose first
 * call the gate would refuse isn't claimed or started. The gate also wraps the judge's model, so
 * every attempt, provider and malformed-verdict retries included, counts against it and is
 * refused before anything is reserved. A stop (the gate, cancellation, the budget, an accounting
 * problem, a provider error) saves nothing for the task it interrupted, keeps every verdict
 * already saved, and releases its lease; the next invocation continues from there.
 */
export async function judgeCalibration(
  packet: LabelPacket,
  deps: {
    pool: Pool;
    store: EvalStore;
    judge: Judge;
    budgetFor: () => Budget;
    priceOf: (model: string) => ModelPricing;
    backoffMs?: (retry: number) => number;
    refusalFor?: (operation: ChatOperation) => string | null;
    signal?: AbortSignal;
    /** Private diagnosis: each reply of each task, before its verdict is used (see judgeAnswer). */
    capture?: (task: LabelTask, reply: JudgeReply) => Promise<void>;
    /**
     * The round's effective binding (roundBinding): the judge, and the policy its replies are
     * read under, that the round's verdicts must come from. Without it, the packet's own judge.
     */
    binding?: Pick<RoundBinding, "judgeId" | "rubric" | "parserPolicy">;
  },
): Promise<{ judged: number; errors: number; busy: number; stoppedBy: string | null }> {
  const id = judgeId(deps.judge);
  const policy = judgeParser(deps.judge); // throws, sending nothing, on a mismatched judge
  const bound = deps.binding ?? { judgeId: packet.judgeId, rubric: packet.rubric };
  if (id !== bound.judgeId)
    throw new Error(`Round ${packet.round} is for another judge or rubric (${bound.rubric}).`);
  if (
    deps.binding &&
    (policy.id !== deps.binding.parserPolicy.id ||
      parserPolicyIdentity(policy) !== deps.binding.parserPolicy.fingerprint)
  )
    throw new Error(
      `Round ${packet.round}'s verdicts are read under ${deps.binding.parserPolicy.id}, not this judge's ${policy.id}.`,
    );
  const counts = { judged: 0, errors: 0, busy: 0, stoppedBy: null as string | null };
  const leases = await WorkLeases.open(deps.pool);
  try {
    for (const task of packet.tasks.filter((t) => t.calibration)) {
      const item = verdictItem(task);
      const done = async () =>
        (await deps.store.judgmentFor(packet.runId, item, id, task.inputHash))?.status === "done";
      if (await done()) continue;
      // Before claiming: a cancelled invocation, or one its gate would refuse, starts nothing.
      const refused = deps.signal?.aborted ? "cancelled" : (deps.refusalFor?.("count") ?? null);
      if (refused) {
        counts.stoppedBy = refused;
        return counts;
      }
      const key = judgeKey(packet.runId, item, id);
      if (!(await leases.claim(key))) {
        counts.busy++;
        continue;
      }
      try {
        if (await done()) continue;
        const judged = await judgeAnswer(task.input, {
          judge: deps.judge,
          budget: deps.budgetFor(),
          priceOf: deps.priceOf,
          ...(deps.backoffMs && { backoffMs: deps.backoffMs }),
          ...(deps.signal && { signal: deps.signal }),
          ...(deps.capture && { capture: (reply: JudgeReply) => deps.capture!(task, reply) }),
        });
        await deps.store.saveJudgment(packet.runId, item, id, {
          status: "done",
          inputHash: task.inputHash,
          ...judged,
        });
        counts.judged++;
      } catch (err) {
        // An unusable verdict is this task's problem; anything else (quota, budget, provider)
        // stops the run, to be continued later.
        if (!(err instanceof JudgeError) || deps.signal?.aborted) {
          counts.stoppedBy = deps.signal?.aborted
            ? "cancelled"
            : err instanceof Error
              ? `${err.name}: ${err.message}`
              : String(err);
          return counts;
        }
        await deps.store.saveJudgment(packet.runId, item, id, {
          status: "error",
          inputHash: task.inputHash,
          error: err.message,
          ...judgeMetadataOf(err),
        });
        counts.errors++;
      } finally {
        await leases.release(key);
      }
    }
  } finally {
    await leases.close();
  }
  return counts;
}

/**
 * A round's parser-policy amendment (eval/labels/round-N/parser-policy.json): the policy its
 * verdicts are read under, when it isn't strict-1, bound to the round's packet and judge. The
 * packet itself never changes. Written once, before the round's agreement.
 */
export interface ParserAmendment {
  schema: 1;
  round: number;
  packetSha256: string;
  judgeId: string;
  rubric: string;
  from: ParserPolicy["id"];
  policy: { id: ParserPolicy["id"]; fingerprint: string; rules: string[] };
  reason: string;
  authorizedOn: string;
}

/** Records a round's parser-policy amendment, once, while its agreement doesn't exist yet. */
export async function writeParserAmendment(
  round: number,
  policy: ParserPolicy,
  opts: { reason: string; authorizedOn: string; root?: string },
): Promise<ParserAmendment> {
  const root = opts.root ?? ".";
  const paths = roundPaths(round, root);
  if (existsSync(paths.parserPolicy)) throw new Error(`${paths.parserPolicy} already exists.`);
  if (existsSync(paths.agreement))
    throw new Error(`Round ${round}'s agreement exists: its parser policy is fixed.`);
  if (existsSync(paths.judgeTransition(1)))
    throw new Error(
      `Round ${round}'s judge has changed: an amendment would rewrite what came first.`,
    );
  const { current } = split(await loadRounds(root), round);
  if (current.packet.restarts)
    throw new Error(`Round ${round} keeps the judge and policy of the round it restarted.`);
  if (policy.id === STRICT_PARSER.id) throw new Error("strict-1 needs no amendment.");
  if (policy.id === "verdict-schema-1")
    throw new Error(
      "The schema protocol is a judge's, not an amendment: record a judge transition.",
    );
  const amendment: ParserAmendment = {
    schema: 1,
    round,
    packetSha256: (await fileSha256(paths.packet))!,
    judgeId: current.packet.judgeId,
    rubric: current.packet.rubric,
    from: STRICT_PARSER.id,
    policy: { id: policy.id, fingerprint: parserPolicyIdentity(policy), rules: policy.rules },
    reason: opts.reason,
    authorizedOn: opts.authorizedOn,
  };
  await writeFile(paths.parserPolicy, JSON.stringify(amendment, null, 2) + "\n", { flag: "wx" });
  return amendment;
}

export interface RoundParserPolicy {
  id: ParserPolicy["id"];
  fingerprint: string;
  /** The amendment file's sha256, or null when the round has none (strict-1). */
  amendmentSha256: string | null;
  problems: string[];
}

/**
 * The parser policy a round's verdicts are read under: strict-1, or its amendment's, which must
 * name this round's packet as it is and its judge, and a policy the code still implements
 * exactly (the same fingerprint).
 */
export async function roundParserPolicy(round: number, root = "."): Promise<RoundParserPolicy> {
  const paths = roundPaths(round, root);
  if (!existsSync(paths.parserPolicy))
    return {
      id: STRICT_PARSER.id,
      fingerprint: parserPolicyIdentity(STRICT_PARSER),
      amendmentSha256: null,
      problems: [],
    };
  const amendment = JSON.parse(await readFile(paths.parserPolicy, "utf8")) as ParserAmendment;
  const { current } = split(await loadRounds(root), round);
  const problems: string[] = [];
  if (amendment.schema !== 1 || amendment.round !== round)
    problems.push("the parser amendment isn't this round's");
  if (amendment.packetSha256 !== (await fileSha256(paths.packet)))
    problems.push("the parser amendment names another packet");
  if (amendment.judgeId !== current.packet.judgeId)
    problems.push("the parser amendment names another judge");
  const known = PARSER_POLICIES[amendment.policy.id];
  if (!known) problems.push(`unknown parser policy ${amendment.policy.id}`);
  else if (parserPolicyIdentity(known) !== amendment.policy.fingerprint)
    problems.push(`parser policy ${amendment.policy.id} no longer behaves as recorded`);
  return {
    id: amendment.policy.id,
    fingerprint: amendment.policy.fingerprint,
    amendmentSha256: await fileSha256(paths.parserPolicy),
    problems,
  };
}

/**
 * Whether a stored verdict counts under a round's parser policy. A verdict the strict rule read
 * counts under every free-text policy, since each runs it first, unchanged: that includes every
 * record without a parse record, all made under strict-1. One the prose-prefix fallback read
 * counts only under prose-prefix-1, as the code implements it now. Under the schema protocol,
 * only a verdict that protocol read, as the code implements it now, counts, and it counts under
 * no other policy.
 */
export function parseAccepted(
  policy: ParserPolicy["id"],
  parse: VerdictParse | undefined,
): boolean {
  if (policy === "verdict-schema-1")
    return (
      parse?.policy === "verdict-schema-1" &&
      parse.path === "schema" &&
      parse.fingerprint === parserPolicyIdentity(PARSER_POLICIES["verdict-schema-1"])
    );
  if (!parse || parse.path === "strict") return true;
  return (
    policy === "prose-prefix-1" &&
    parse.policy === "prose-prefix-1" &&
    parse.fingerprint === parserPolicyIdentity(PARSER_POLICIES["prose-prefix-1"])
  );
}

/** A judge as a round's verdicts are bound to it: its id, rubric, context and reading policy. */
export interface BoundJudge {
  judgeId: string;
  rubric: string;
  context: Rubric["context"];
  parserPolicy: { id: ParserPolicy["id"]; fingerprint: string };
}

/**
 * An append-only change of a round's judge (eval/labels/round-N/judge-transition-K.json), for
 * the same packet, unchanged: same tasks, inputs, order and calibration. It names the judge the
 * verdicts were bound to before and the one they're bound to now, and follows the round's latest
 * record by its sha256 (the parser amendment, the packet when there's none, or the previous
 * transition), which stays as it is. Written once, before the round's agreement. The earlier
 * judge's verdicts don't carry over: the new judge judges every task again.
 */
export interface JudgeTransition {
  schema: 1;
  round: number;
  /** 1 for the round's first transition, then one more for each. */
  sequence: number;
  packetSha256: string;
  follows: { file: string; sha256: string };
  from: BoundJudge;
  /** The new judge, with the identity its id is the hash of. */
  to: BoundJudge & { identity: JudgeIdentity };
  verdictsCarryOver: false;
  reason: string;
  authorization: { on: string; scope: string };
}

/**
 * The judge a round's verdicts must come from now: the packet's own, read under the round's
 * parser policy (strict-1 or its amendment's), then each judge transition in order.
 */
export interface RoundBinding extends BoundJudge {
  round: number;
  packetSha256: string | null;
  /** The parser amendment's sha256, or null when the round has none. */
  amendmentSha256: string | null;
  /** The transitions applied, in order; empty while the packet's own judge stands. */
  transitions: { sequence: number; sha256: string }[];
  problems: string[];
}

/** The context a packet's tasks show: the complete answer (v2 on), or the sentences only. */
const packetContext = (packet: LabelPacket): Rubric["context"] =>
  packet.tasks.every((t) => typeof t.input.answer === "string") ? "answer" : "sentences";

const sameJson = (a: unknown, b: unknown) => canonicalJson(a) === canonicalJson(b);

/** Problems with transition `t` as the next step after `from`, the latest record `follows`. */
function transitionProblems(
  t: JudgeTransition,
  expected: {
    round: number;
    sequence: number;
    packetSha256: string | null;
    follows: { file: string; sha256: string | null };
    from: BoundJudge;
  },
): string[] {
  const k = `judge transition ${expected.sequence}`;
  const problems: string[] = [];
  if (t.schema !== 1 || t.round !== expected.round || t.sequence !== expected.sequence)
    problems.push(`${k} isn't this round's transition ${expected.sequence}`);
  if (t.packetSha256 !== expected.packetSha256) problems.push(`${k} names another packet`);
  if (!sameJson(t.follows, expected.follows))
    problems.push(`${k} doesn't follow the round's latest record (${expected.follows.file})`);
  if (!sameJson(t.from, expected.from))
    problems.push(`${k} starts from another judge than the one the round was bound to`);
  if (t.to.context !== expected.from.context)
    problems.push(`${k}'s judge sees another context than the packet's tasks`);
  if (identityHash(t.to.identity) !== t.to.judgeId || t.to.identity.rubric !== t.to.rubric)
    problems.push(`${k}'s judge id isn't its identity's`);
  const known = PARSER_POLICIES[t.to.parserPolicy.id];
  if (!known) problems.push(`${k} names an unknown policy ${t.to.parserPolicy.id}`);
  else if (parserPolicyIdentity(known) !== t.to.parserPolicy.fingerprint)
    problems.push(`${k}'s policy ${t.to.parserPolicy.id} no longer behaves as recorded`);
  // A schema judge's protocol is in its identity: it must be the one its verdicts are read under.
  const protocol = (t.to.identity as { protocol?: { id: string; fingerprint: string } }).protocol;
  if (protocol && !sameJson(protocol, t.to.parserPolicy))
    problems.push(`${k}'s judge reads its replies under another protocol than recorded`);
  if (t.verdictsCarryOver !== false) problems.push(`${k} would carry earlier verdicts over`);
  return problems;
}

/**
 * Problems with a restarted round's start: the replaced round's files must be as the restart
 * recorded them, its binding must still be the one the restart keeps, and only an aggregate-only
 * exposure can be presented as blind.
 */
async function restartBindingProblems(
  restart: AnnotationRestart,
  round: number,
  packet: LabelPacket,
  root: string,
): Promise<string[]> {
  const replaced = roundPaths(restart.round, root);
  const problems: string[] = [];
  for (const [name, file, sha] of [
    ["packet", replaced.packet, restart.packetSha256],
    ["labels", replaced.labels, restart.labelsSha256],
    ["agreement", replaced.agreement, restart.agreementSha256],
  ] as const) {
    if ((await fileSha256(file)) !== sha)
      problems.push(`round ${restart.round}'s ${name} changed after the restart`);
  }
  const before = await roundBinding(restart.round, root);
  problems.push(...before.problems);
  const kept = {
    judgeId: before.judgeId,
    rubric: before.rubric,
    context: before.context,
    parserPolicy: before.parserPolicy,
  };
  if (!sameJson(kept, restart.binding))
    problems.push(`the restart's judge isn't the one round ${restart.round} is bound to`);
  if (restart.binding.context !== packetContext(packet))
    problems.push(`round ${round}'s tasks show another context than its judge sees`);
  if (existsSync(roundPaths(round, root).parserPolicy))
    problems.push(`round ${round} takes its policy from its restart, not an amendment`);
  if (restart.exposure.statement !== "aggregate-only")
    problems.push(`round ${round}'s inputs were exposed per item, so it can't be a blind round`);
  return problems;
}

/** The judge a round's verdicts are bound to now, with every problem in the chain of records. */
export async function roundBinding(round: number, root = "."): Promise<RoundBinding> {
  const paths = roundPaths(round, root);
  const { current } = split(await loadRounds(root), round);
  const packetSha256 = await fileSha256(paths.packet);
  const restart = current.packet.restarts;
  // A restarted round starts from the binding it kept; any other from its packet and amendment.
  const policy = restart
    ? { ...restart.binding.parserPolicy, amendmentSha256: null, problems: [] }
    : await roundParserPolicy(round, root);
  const problems = [
    ...policy.problems,
    ...(restart ? await restartBindingProblems(restart, round, current.packet, root) : []),
  ];
  let bound: BoundJudge = {
    judgeId: current.packet.judgeId,
    rubric: current.packet.rubric,
    context: packetContext(current.packet),
    parserPolicy: { id: policy.id as ParserPolicy["id"], fingerprint: policy.fingerprint },
  };
  let follows = policy.amendmentSha256
    ? { file: path.basename(paths.parserPolicy), sha256: policy.amendmentSha256 }
    : { file: path.basename(paths.packet), sha256: packetSha256 };
  const transitions: RoundBinding["transitions"] = [];
  for (let sequence = 1; existsSync(paths.judgeTransition(sequence)); sequence++) {
    const file = paths.judgeTransition(sequence);
    const t = JSON.parse(await readFile(file, "utf8")) as JudgeTransition;
    problems.push(
      ...transitionProblems(t, { round, sequence, packetSha256, follows, from: bound }),
    );
    const sha = (await fileSha256(file))!;
    transitions.push({ sequence, sha256: sha });
    bound = {
      judgeId: t.to.judgeId,
      rubric: t.to.rubric,
      context: t.to.context,
      parserPolicy: t.to.parserPolicy,
    };
    follows = { file: path.basename(file), sha256: sha };
  }
  const files = (await readdir(paths.dir)).filter((n) => /^judge-transition-.*\.json$/.test(n));
  if (files.length !== transitions.length)
    problems.push("a judge transition file is out of sequence");
  return {
    ...bound,
    round,
    packetSha256,
    amendmentSha256: policy.amendmentSha256,
    transitions,
    problems,
  };
}

/**
 * Records a change of the round's judge, once, while its agreement doesn't exist yet: from the
 * judge the round is bound to now, to `judge`, for the packet as it is. The new judge must see
 * the tasks' inputs unchanged, so labels of those inputs stay valid. Nothing else is written.
 */
export async function writeJudgeTransition(
  round: number,
  judge: Judge,
  opts: { reason: string; authorization: { on: string; scope: string }; root?: string },
): Promise<JudgeTransition> {
  const root = opts.root ?? ".";
  const paths = roundPaths(round, root);
  if (existsSync(paths.agreement))
    throw new Error(`Round ${round}'s agreement exists: its judge is fixed.`);
  const binding = await roundBinding(round, root);
  if (binding.problems.length)
    throw new Error(`Round ${round}'s judge binding isn't usable: ${binding.problems.join("; ")}`);
  const policy = judgeParser(judge);
  const to: JudgeTransition["to"] = {
    judgeId: judgeId(judge),
    rubric: judge.rubric.version,
    context: judge.rubric.context,
    parserPolicy: { id: policy.id, fingerprint: parserPolicyIdentity(policy) },
    identity: judgeIdentity(judge),
  };
  if (to.judgeId === binding.judgeId && sameJson(to.parserPolicy, binding.parserPolicy))
    throw new Error(`Round ${round} is already bound to this judge.`);
  if (to.context !== binding.context)
    throw new Error(
      `The new judge sees the ${to.context} context; round ${round}'s tasks show the ${binding.context} context.`,
    );
  const { current } = split(await loadRounds(root), round);
  for (const t of current.packet.tasks) {
    if (t.inputHash !== judgeInputHash(t.input))
      throw new Error(`${t.id}'s input doesn't match its hash.`);
    buildJudgeMessage(t.input, judge.rubric); // throws for an input of another context
  }
  const last = binding.transitions.at(-1);
  const transition: JudgeTransition = {
    schema: 1,
    round,
    sequence: binding.transitions.length + 1,
    packetSha256: binding.packetSha256!,
    follows: last
      ? { file: path.basename(paths.judgeTransition(last.sequence)), sha256: last.sha256 }
      : binding.amendmentSha256
        ? { file: path.basename(paths.parserPolicy), sha256: binding.amendmentSha256 }
        : { file: path.basename(paths.packet), sha256: binding.packetSha256! },
    from: {
      judgeId: binding.judgeId,
      rubric: binding.rubric,
      context: binding.context,
      parserPolicy: binding.parserPolicy,
    },
    to,
    verdictsCarryOver: false,
    reason: opts.reason,
    authorization: opts.authorization,
  };
  await writeFile(
    paths.judgeTransition(transition.sequence),
    JSON.stringify(transition, null, 2) + "\n",
    { flag: "wx" },
  );
  return transition;
}

/**
 * The stored verdicts a round can use, by exact key: its run, the task's item, the bound judge
 * and the task's input hash, read under the bound policy. That key is what makes reuse safe: a
 * verdict of any other input or judge simply isn't found, and one its protocol didn't read is
 * set apart. Calls nothing.
 */
export async function boundVerdicts(
  packet: LabelPacket,
  binding: Pick<BoundJudge, "judgeId" | "parserPolicy">,
  store: Pick<EvalStore, "judgmentFor">,
) {
  const verdicts: AgreementRecord["verdicts"] = [];
  const missing: string[] = [];
  const otherPolicy: string[] = [];
  for (const t of packet.tasks) {
    const j = await store.judgmentFor(packet.runId, verdictItem(t), binding.judgeId, t.inputHash);
    if (j?.status === "done" && j.verdict && parseAccepted(binding.parserPolicy.id, j.parser))
      verdicts.push({
        task: t.id,
        inputHash: t.inputHash,
        verdict: j.verdict,
        parse: j.parser?.path ?? "strict",
      });
    else if (j?.status === "done") otherPolicy.push(t.id);
    else missing.push(t.id);
  }
  return { verdicts, missing, otherPolicy };
}

/**
 * The round that replaces the latest round's human annotations, after it failed: the same exact
 * inputs for the same judge, each needing a fresh annotation, with the stored verdicts of those
 * inputs reused. It changes no other round's files and calls nothing. It refuses unless the
 * failed round verifies, the configured judge is its bound judge, every stored answer still
 * gives its task's input, and every task has a usable verdict, so labeling and agreement can
 * never need a provider. With `dryRun` it writes nothing.
 */
export async function restartRound(opts: {
  root?: string;
  store: EvalStore;
  judge: Judge;
  items: EvalItem[];
  reason: string;
  authorizedOn: string;
  exposure: AnnotationExposure;
  at?: Date;
  dryRun?: boolean;
}): Promise<{ packet: LabelPacket; reusedVerdicts: number }> {
  const root = opts.root ?? ".";
  if (!opts.reason.trim()) throw new Error("A restart needs its reason.");
  if (opts.exposure.statement !== "aggregate-only")
    throw new Error(
      "Per-item decisions or calibration identities were seen, so these inputs can't be presented as a blind validation. Nothing was written: docs/M4-PLAN.md has the recovery plan.",
    );
  const rounds = await loadRounds(root);
  const last = rounds.at(-1);
  if (!last) throw new Error("No round to restart: run prepare first.");
  const checked = await verifyAgreement(last.round, root);
  if (checked.problems.length)
    throw new Error(`Round ${last.round}'s agreement isn't usable: ${checked.problems.join("; ")}`);
  if (checked.record!.report.passes)
    throw new Error(`Round ${last.round} passed; its annotations stand.`);
  const binding = await roundBinding(last.round, root);
  if (binding.problems.length)
    throw new Error(`Round ${last.round}'s binding isn't usable: ${binding.problems.join("; ")}`);
  const policy = judgeParser(opts.judge);
  if (
    judgeId(opts.judge) !== binding.judgeId ||
    policy.id !== binding.parserPolicy.id ||
    parserPolicyIdentity(policy) !== binding.parserPolicy.fingerprint
  )
    throw new Error(
      `A restart keeps round ${last.round}'s judge (${binding.judgeId.slice(0, 8)}…, rubric ${binding.rubric}, ${binding.parserPolicy.id}); this isn't it.`,
    );
  const outcomes = await doneOutcomes(opts.store, last.packet.runId);
  const byId = new Map(opts.items.map((i) => [i.id, i]));
  for (const t of last.packet.tasks.filter((t) => !t.calibration)) {
    const item = byId.get(t.itemId);
    const outcome = outcomes.get(t.itemId);
    if (
      !item ||
      !outcome ||
      judgeInputHash(judgeInputFor(item, outcome, { context: binding.context })) !== t.inputHash
    )
      throw new Error(`${t.id}'s stored answer no longer gives its input.`);
  }
  const { verdicts, missing, otherPolicy } = await boundVerdicts(last.packet, binding, opts.store);
  const tasks = new Map(last.packet.tasks.map((t) => [t.id, t]));
  const misfit = verdicts.filter(({ task, verdict }) => {
    const { input } = tasks.get(task)!;
    return (
      verdict.rubric !== binding.rubric ||
      verdict.key_points.length !== input.keyPoints.length ||
      verdict.sentences.length !== input.sentences.length
    );
  });
  if (missing.length || otherPolicy.length || misfit.length)
    throw new Error(
      `A restart reuses verdicts and makes no call, but ${missing.length} task(s) have none, ` +
        `${otherPolicy.length} were read under another policy, and ${misfit.length} don't fit their task.`,
    );
  const paths = roundPaths(last.round, root);
  const restart: AnnotationRestart = {
    round: last.round,
    reason: opts.reason.trim(),
    authorizedOn: opts.authorizedOn,
    packetSha256: (await fileSha256(paths.packet))!,
    labelsSha256: (await fileSha256(paths.labels))!,
    agreementSha256: checked.sha256!,
    binding: {
      judgeId: binding.judgeId,
      rubric: binding.rubric,
      context: binding.context,
      parserPolicy: binding.parserPolicy,
    },
    exposure: opts.exposure,
  };
  const packets = rounds.map((r) => r.packet);
  const packet = restartPacket(packets, restart, opts.at ?? new Date());
  const problems = packetProblems(packet, packets);
  if (problems.length) throw new Error(`The restart isn't valid: ${problems.join("; ")}`);
  if (!opts.dryRun) await savePacket(packet, root);
  return { packet, reusedVerdicts: verdicts.length };
}

export interface AgreementRecord {
  /**
   * 3 from judge transitions on (2026-10-25): its judge and policy are the round's binding, and
   * it names the transitions. 2 added the parser policy; 1 was strict-1 only.
   */
  schema: 1 | 2 | 3;
  round: number;
  rubric: string;
  judgeId: string;
  runId: string;
  packetSha256: string;
  /** The policy its verdicts were read under (schema 2): strict-1, or the round's amendment's. */
  parserPolicy?: { id: ParserPolicy["id"]; fingerprint: string; amendmentSha256: string | null };
  /** The round's judge transitions it was made under (schema 3); none before them. */
  judgeTransitions?: { sequence: number; sha256: string }[];
  /** On a restarted round: the round it replaced, and what was known to be exposed then. */
  annotationRestart?: { round: number; exposure: AnnotationExposure };
  /** Every labels file the round's labels come from, with the commit that holds it. */
  labelFiles: { round: number; sha256: string; commit: string }[];
  /** The judge's verdicts on exactly the tasks' inputs, published now that labels are fixed. */
  verdicts: { task: string; inputHash: string; verdict: JudgeVerdict; parse?: ParsePath }[];
  verdictsSha256: string;
  report: AgreementReport;
  at: string;
}

const verdictsSha256 = (verdicts: AgreementRecord["verdicts"]) => sha256(canonicalJson(verdicts));

function split(rounds: RoundFiles[], round: number) {
  const index = rounds.findIndex((r) => r.round === round);
  if (index < 0) throw new Error(`No round ${round}.`);
  return { current: rounds[index]!, earlier: rounds.slice(0, index) };
}

const pct = (v: number | null) => (v === null ? "—" : `${(v * 100).toFixed(1)}%`);
const row = (name: string, s: KindStats) =>
  `| ${name} | ${s.n} | ${pct(s.agreement)} | ${s.kappa === null ? "—" : s.kappa.toFixed(3)} | ${s.humanNo} | ${s.judgeNo} |`;

export function agreementMarkdown(record: AgreementRecord): string {
  const { report } = record;
  return [
    `# Judge agreement, round ${record.round} (rubric ${record.rubric})`,
    "",
    `${report.tasks} tasks (${report.calibrationTasks} calibration). Labels: ${record.labelFiles
      .map((f) => `round ${f.round} at ${f.commit.slice(0, 12)}`)
      .join(", ")}.`,
    `Pass: ≥ ${AGREEMENT_THRESHOLD * 100}% agreement on both decision kinds, with at least ${MIN_NEGATIVES} human "no" labels each.`,
    ...(record.annotationRestart
      ? [
          `Annotation restart of round ${record.annotationRestart.round}: its labels aren't used, and every task here was labeled afresh. Verdicts are the stored ones of the same exact inputs and judge. Exposure recorded: ${record.annotationRestart.exposure.statement}.`,
        ]
      : []),
    "",
    "| decisions | n | agreement | Cohen's kappa | human no | judge no |",
    "| --- | --- | --- | --- | --- | --- |",
    row("key points present", report.keyPoints),
    row("sentences supported", report.sentences),
    row("pooled", report.pooled),
    "",
    `**${report.passes ? "PASS" : "FAIL"}**${report.problems.length ? `: ${report.problems.join("; ")}` : ""}`,
    "",
  ].join("\n");
}

/**
 * Compares a round's committed labels with its judge's verdicts and writes the round's
 * agreement.json and .md, once: a round's agreement is never rewritten. It refuses while any
 * label is missing, uncommitted or for another input, or any verdict is missing.
 */
export async function writeAgreement(
  round: number,
  opts: { root?: string; store: EvalStore; at?: Date },
): Promise<AgreementRecord> {
  const root = opts.root ?? ".";
  const paths = roundPaths(round, root);
  if (existsSync(paths.agreement)) throw new Error(`${paths.agreement} already exists.`);
  const { current, earlier } = split(await loadRounds(root), round);
  const labeling = labelingProblems(current, earlier, root);
  if (labeling.length) throw new Error(`Labels aren't final: ${labeling.slice(0, 5).join("; ")}`);
  const { packet } = current;
  // The judge and policy the verdicts must come from: the packet's, its amendment's, then each
  // judge transition's. Another judge's verdicts, the earlier one's included, never count.
  const binding = await roundBinding(round, root);
  if (binding.problems.length)
    throw new Error(`Round ${round}'s judge binding isn't usable: ${binding.problems.join("; ")}`);
  const policy = binding.parserPolicy;
  const { verdicts, missing, otherPolicy } = await boundVerdicts(packet, binding, opts.store);
  if (otherPolicy.length)
    throw new Error(
      `${otherPolicy.length} task(s) have verdicts read under another parser policy than round ${round}'s (${policy.id}).`,
    );
  if (missing.length) {
    throw new Error(
      `${missing.length} task(s) have no verdict from round ${round}'s judge (rubric ${binding.rubric}): ` +
        `judge Phase A (npm run eval -- --subset dev --yes) and the calibration tasks first.`,
    );
  }
  const labels = resolveLabels(current, earlier);
  const files = [...new Set(packet.tasks.map((t) => t.reused?.round ?? round))].sort(
    (a, b) => a - b,
  );
  const record: AgreementRecord = {
    schema: 3,
    round,
    rubric: binding.rubric,
    judgeId: binding.judgeId,
    runId: packet.runId,
    packetSha256: (await fileSha256(paths.packet))!,
    parserPolicy: {
      id: policy.id,
      fingerprint: policy.fingerprint,
      amendmentSha256: binding.amendmentSha256,
    },
    judgeTransitions: binding.transitions,
    ...(packet.restarts && {
      annotationRestart: { round: packet.restarts.round, exposure: packet.restarts.exposure },
    }),
    labelFiles: await Promise.all(
      files.map(async (r) => {
        const file = roundPaths(r, root).labels;
        return { round: r, sha256: (await fileSha256(file))!, commit: committedFile(file, root)! };
      }),
    ),
    verdicts,
    verdictsSha256: verdictsSha256(verdicts),
    report: agreementReport(
      packet,
      labels,
      new Map(verdicts.map((v) => [v.task, v.verdict])),
      earlier.map((r) => r.packet),
      binding.rubric,
    ),
    at: (opts.at ?? new Date()).toISOString(),
  };
  await writeFile(paths.agreement, JSON.stringify(record, null, 2) + "\n", { flag: "wx" });
  await writeFile(paths.agreementMarkdown, agreementMarkdown(record));
  return record;
}

/**
 * Checks a round's agreement record against the files as they are now: everything committed,
 * the packet and label files unchanged since it was made, its verdicts intact and on the tasks'
 * inputs, and its report reproducible from them.
 */
export async function verifyAgreement(
  round: number,
  root = ".",
): Promise<{ record: AgreementRecord | null; sha256: string | null; problems: string[] }> {
  const paths = roundPaths(round, root);
  if (!existsSync(paths.agreement))
    return { record: null, sha256: null, problems: [`round ${round} has no agreement report`] };
  const record = JSON.parse(await readFile(paths.agreement, "utf8")) as AgreementRecord;
  const sha = await fileSha256(paths.agreement);
  const problems: string[] = [];
  const { current, earlier } = split(await loadRounds(root), round);
  if ((record.schema !== 1 && record.schema !== 2 && record.schema !== 3) || record.round !== round)
    problems.push("not this round's record");
  // The judge and parser policy it was made under must still be the round's binding: the same
  // amendment and transitions, each still behaving as recorded.
  const binding = await roundBinding(round, root);
  problems.push(...binding.problems);
  const recorded = record.parserPolicy ?? {
    id: STRICT_PARSER.id,
    fingerprint: parserPolicyIdentity(STRICT_PARSER),
    amendmentSha256: null,
  };
  if (
    canonicalJson(recorded) !==
    canonicalJson({
      id: binding.parserPolicy.id,
      fingerprint: binding.parserPolicy.fingerprint,
      amendmentSha256: binding.amendmentSha256,
    })
  )
    problems.push(`round ${round}'s parser policy changed after the agreement`);
  if (!sameJson(record.judgeTransitions ?? [], binding.transitions))
    problems.push(`round ${round}'s judge transitions changed after the agreement`);
  const restart = current.packet.restarts;
  if (
    !sameJson(
      record.annotationRestart ?? null,
      restart ? { round: restart.round, exposure: restart.exposure } : null,
    )
  )
    problems.push("the record doesn't match the round's annotation restart");
  if (record.packetSha256 !== (await fileSha256(paths.packet)))
    problems.push(`round ${round}'s packet changed after the agreement`);
  if (record.judgeId !== binding.judgeId || record.rubric !== binding.rubric)
    problems.push("the record names another judge than the round's binding");
  const expectedFiles = [...new Set(current.packet.tasks.map((t) => t.reused?.round ?? round))];
  for (const r of expectedFiles) {
    const file = roundPaths(r, root).labels;
    const entry = record.labelFiles.find((f) => f.round === r);
    if (!entry || entry.sha256 !== (await fileSha256(file)))
      problems.push(`round ${r}'s labels changed after the agreement`);
  }
  const files = [
    paths.agreement,
    paths.packet,
    ...(existsSync(paths.parserPolicy) ? [paths.parserPolicy] : []),
    ...binding.transitions.map((t) => paths.judgeTransition(t.sequence)),
    ...expectedFiles.map((r) => roundPaths(r, root).labels),
  ];
  for (const file of uncommitted(files, root)) problems.push(`commit ${file}`);
  if (record.verdictsSha256 !== verdictsSha256(record.verdicts))
    problems.push("the recorded verdicts don't match their hash");
  const tasks = new Map(current.packet.tasks.map((t) => [t.id, t]));
  if (record.verdicts.some((v) => tasks.get(v.task)?.inputHash !== v.inputHash))
    problems.push("a recorded verdict is for a different input");
  const report = agreementReport(
    current.packet,
    resolveLabels(current, earlier),
    new Map(record.verdicts.map((v) => [v.task, v.verdict])),
    earlier.map((r) => r.packet),
    binding.rubric,
  );
  if (canonicalJson(report) !== canonicalJson(record.report))
    problems.push("the report doesn't follow from the packet, labels and verdicts");
  return { record, sha256: sha, problems };
}

export type ValidatedJudge =
  | {
      judgeId: string;
      rubric: string;
      /** The parser policy its validation's verdicts were read under, and its fingerprint. */
      parserPolicy: ParserPolicy["id"];
      parserFingerprint: string;
      round: number;
      agreementSha256: string;
      reason: null;
    }
  | { judgeId: null; reason: string };

/**
 * The judge validation currently stands on: the latest round, if its committed agreement record
 * verifies and passes. Experiment judging, selection and the final evaluation require it.
 */
export async function validatedJudge(root = "."): Promise<ValidatedJudge> {
  const rounds = await loadRounds(root);
  const last = rounds.at(-1);
  if (!last) return { judgeId: null, reason: "no validation round yet (npm run eval:label)" };
  const checked = await verifyAgreement(last.round, root);
  if (checked.problems.length)
    return { judgeId: null, reason: `round ${last.round}: ${checked.problems.join("; ")}` };
  const record = checked.record!;
  if (!record.report.passes)
    return {
      judgeId: null,
      reason: `round ${last.round} (rubric ${record.rubric}) failed: eval:label -- revise after a rubric change, or -- restart for unusable annotations`,
    };
  return {
    judgeId: record.judgeId,
    rubric: record.rubric,
    parserPolicy: record.parserPolicy?.id ?? STRICT_PARSER.id,
    parserFingerprint: record.parserPolicy?.fingerprint ?? parserPolicyIdentity(STRICT_PARSER),
    round: record.round,
    agreementSha256: checked.sha256!,
    reason: null,
  };
}
