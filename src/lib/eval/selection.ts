import { existsSync } from "node:fs";
import { readdir, readFile } from "node:fs/promises";
import path from "node:path";
import { canonicalJson, type DatasetLock } from "./dataset";
import {
  CONFIGS,
  configFor,
  EXPERIMENTS,
  selectConfig,
  type ExperimentConfig,
  type Selection,
} from "./experiments";
import { identityHash, type RunIdentity } from "./identity";
import type { JudgeIdentity } from "./judge";
import { fileSha256, uncommitted } from "./label-files";
import type { Aggregates } from "./metrics";
import {
  basisProblems,
  evaluationBasis,
  type EvaluationBasis,
  type QualifiedJudge,
} from "./qualification";

// Choosing the final config (M4-PLAN §3) from evidence that qualifies: complete, judged
// smoke results under the validated judge, committed, from one dataset lock, and comparable, so
// each arm differs from the baseline only in what its experiment varies.

export const RESULTS_SCHEMA = 2;
export const RESULTS_DIR = "eval/results";
export const SELECTION_FILE = "eval/selection.json";

export interface ResultRun {
  runId: string;
  repetition: number;
  identity: RunIdentity;
  aggregates: Aggregates;
  items: { id: string }[];
}

/** An `npm run eval` results file. Only complete runs are written. */
export interface EvalResultFile {
  schema: typeof RESULTS_SCHEMA;
  kind: "eval";
  status: "complete";
  subset: string;
  includesTest: boolean;
  config: ExperimentConfig;
  dataset: string;
  judge: JudgeIdentity | null;
  judgeId: string | null;
  /** The parser policy its verdicts were read under (from 2026-10-25); absent: strict-1. */
  judgeParser?: { id: string; fingerprint: string } | null;
  /** Absent only on legacy human-mode results; required on every AI-reviewed result. */
  qualification?: EvaluationBasis | null;
  runs: ResultRun[];
}

/** What a run's answers depend on, apart from which repetition or final attempt it is. */
export type ExecutionIdentity = Omit<RunIdentity, "repetition" | "final">;

export const executionIdentity = (identity: RunIdentity): ExecutionIdentity => ({
  kind: identity.kind,
  dataset: identity.dataset,
  fixtures: identity.fixtures,
  corpus: identity.corpus,
  queryEmbedder: identity.queryEmbedder,
  config: identity.config,
  prompt: identity.prompt,
  ...(identity.protocol && { protocol: identity.protocol }),
  answerModel: identity.answerModel,
});

const same = (a: unknown, b: unknown) => canonicalJson(a) === canonicalJson(b);

/** The parts of two identities that differ, by name. */
export const identityDifferences = (a: object, b: object) =>
  [...new Set([...Object.keys(a), ...Object.keys(b)])].filter(
    (k) => !same((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k]),
  );

export interface Evidence {
  /** Repository-relative, with forward slashes. */
  file: string;
  sha256: string;
  result: Partial<EvalResultFile> & Record<string, unknown>;
}

export async function readEvidence(file: string, root = "."): Promise<Evidence> {
  const full = path.join(root, file);
  return {
    file,
    sha256: (await fileSha256(full))!,
    result: JSON.parse(await readFile(full, "utf8")) as Evidence["result"],
  };
}

/** Every results file, oldest first (names start with their timestamp). */
export async function loadResults(root = "."): Promise<Evidence[]> {
  const dir = path.join(root, RESULTS_DIR);
  if (!existsSync(dir)) return [];
  const files = (await readdir(dir)).filter((f) => f.endsWith(".json")).sort();
  return Promise.all(files.map((f) => readEvidence(`${RESULTS_DIR}/${f}`, root)));
}

/** The configs selection compares: the baseline and every arm measured on answers. */
export const SELECTION_CONFIGS = [
  "baseline",
  ...EXPERIMENTS.flatMap((e) => [...e.arms]).filter((a) => !CONFIGS[a]!.retrievalOnly),
];

/** Why one results file can't stand for `config` in the comparison; empty if it can. */
export function resultProblems(ev: Evidence, config: string, lock: DatasetLock): string[] {
  const r = ev.result;
  const problems: string[] = [];
  if (r.schema !== RESULTS_SCHEMA)
    return [`results schema ${String(r.schema)}, not ${RESULTS_SCHEMA}`];
  if (r.kind !== "eval" || r.status !== "complete")
    return [`not a complete eval (${String(r.status)})`];
  if (
    !Array.isArray(r.runs) ||
    r.runs.some((run) => !run?.identity || !run.aggregates || !Array.isArray(run.items))
  )
    return ["malformed runs"];
  if (r.includesTest || r.runs.some((run) => run.identity.final))
    return ["includes test items: selection reads dev only"];
  if (r.subset !== "smoke") problems.push(`subset ${String(r.subset)}, not smoke`);
  if (!same(r.config, configFor(config))) problems.push(`config isn't ${config} as defined now`);
  if (r.dataset !== lock.datasetHash) problems.push("another dataset lock");
  if (!r.judge || !r.judgeId) problems.push("answer-only results: no judge");
  else if (identityHash(r.judge) !== r.judgeId)
    problems.push("the judge identity doesn't match its id");
  const runs = r.runs;
  if (!runs.length) problems.push("no runs");
  const smoke = [...lock.smoke].sort();
  for (const run of runs) {
    const at = `run ${run.repetition}`;
    if (run.runId !== identityHash(run.identity))
      problems.push(`${at}: id doesn't match its identity`);
    if (!same(run.identity.config, configFor(config))) problems.push(`${at}: another config`);
    if (run.identity.dataset !== lock.datasetHash) problems.push(`${at}: another dataset lock`);
    if (run.aggregates.missing !== 0 || run.aggregates.unjudged !== 0)
      problems.push(
        `${at}: ${run.aggregates.missing} missing, ${run.aggregates.unjudged} unjudged`,
      );
    if (!same(run.items.map((i) => i.id).sort(), smoke))
      problems.push(`${at}: items aren't exactly the smoke subset`);
    if (!same(executionIdentity(run.identity), executionIdentity(runs[0]!.identity)))
      problems.push(`${at}: differs from run ${runs[0]!.repetition} beyond its repetition`);
  }
  if (
    new Set(runs.map((run) => run.repetition)).size !== runs.length ||
    new Set(runs.map((run) => run.runId)).size !== runs.length
  )
    problems.push("repeated runs");
  if (config === "baseline" && new Set(runs.map((run) => run.runId)).size < 3)
    problems.push(
      `${new Set(runs.map((run) => run.runId)).size} distinct baseline runs; the noise estimate needs 3`,
    );
  return problems;
}

/**
 * Whether an arm is comparable with the baseline: the same dataset, fixtures, query embedder,
 * prompt, answer protocol and answer model, and the same corpus unless the arm's experiment changes it (chunk
 * size: main-400), in which case the corpus must be the arm's, in the same embedding space.
 */
export function compatibilityProblems(
  baseline: ExecutionIdentity,
  arm: ExecutionIdentity,
): string[] {
  const problems: string[] = [];
  for (const key of [
    "kind",
    "dataset",
    "fixtures",
    "queryEmbedder",
    "prompt",
    "protocol",
    "answerModel",
  ] as const) {
    if (!same(arm[key], baseline[key])) problems.push(`its ${key} differs from the baseline's`);
  }
  if (arm.config.corpus === baseline.config.corpus) {
    if (!same(arm.corpus, baseline.corpus)) problems.push("its corpus differs from the baseline's");
  } else {
    if (arm.corpus.name !== arm.config.corpus)
      problems.push(`its corpus isn't ${arm.config.corpus}`);
    if (!same(arm.corpus.embedding, baseline.corpus.embedding))
      problems.push("its corpus is in another embedding space");
  }
  return problems;
}

export interface SelectionRecord extends Selection {
  schema: 2;
  at: string;
  rule: string;
  lock: { datasetHash: string; testHash: string };
  judge: { judgeId: string; rubric: string; round: number | null; agreementSha256: string };
  qualification?: EvaluationBasis;
  sources: { config: string; file: string; sha256: string }[];
  /** What the final evaluation must run: the chosen config's execution identity. */
  selectedIdentity: ExecutionIdentity;
}

export const SELECTION_RULE =
  "docs/M4-PLAN.md §3: correctness gain > max(3 points, 2 × baseline SD), no gate-threshold regressions; ties keep the baseline";

export class EvidenceError extends Error {
  constructor(readonly problems: string[]) {
    super(`The evidence doesn't qualify:\n- ${problems.join("\n- ")}`);
    this.name = "EvidenceError";
  }
}

/** Runs the rule over one file per config, after checking each and their comparability. */
function decide(
  sources: Map<string, Evidence>,
  lock: DatasetLock,
  judge: Extract<QualifiedJudge, { reason: null }>,
  root: string,
) {
  const problems: string[] = [];
  for (const config of SELECTION_CONFIGS) {
    const ev = sources.get(config);
    if (!ev) {
      problems.push(`${config}: no smoke results`);
      continue;
    }
    for (const p of resultProblems(ev, config, lock)) problems.push(`${ev.file}: ${p}`);
    for (const p of basisProblems(ev.result.qualification, judge))
      problems.push(`${ev.file}: ${p}`);
    if (ev.result.judgeId && ev.result.judgeId !== judge.judgeId)
      problems.push(`${ev.file}: judged by another judge or rubric than the validated one`);
    if (ev.result.judgeId && (ev.result.judgeParser?.id ?? "strict-1") !== judge.parserPolicy)
      problems.push(`${ev.file}: verdicts read under another parser policy than the validated one`);
    else if (
      ev.result.judgeParser?.fingerprint !== undefined &&
      ev.result.judgeParser.fingerprint !== judge.parserFingerprint
    )
      problems.push(`${ev.file}: verdicts read under another version of the validated policy`);
  }
  const files = [...sources.values()].map((ev) => path.join(root, ev.file));
  for (const file of uncommitted(files, root))
    problems.push(`${path.relative(root, file).split(path.sep).join("/")}: not committed`);
  if (problems.length) throw new EvidenceError(problems);
  const identity = (config: string) =>
    executionIdentity(sources.get(config)!.result.runs![0]!.identity);
  for (const config of SELECTION_CONFIGS.filter((c) => c !== "baseline")) {
    for (const p of compatibilityProblems(identity("baseline"), identity(config)))
      problems.push(`${sources.get(config)!.file}: ${p}`);
  }
  if (problems.length) throw new EvidenceError(problems);
  const runs = (config: string) => sources.get(config)!.result.runs!.map((r) => r.aggregates);
  const selection = selectConfig(
    runs("baseline"),
    SELECTION_CONFIGS.filter((c) => c !== "baseline").map((config) => ({
      config,
      runs: runs(config),
    })),
  );
  return { selection, selectedIdentity: identity(selection.chosen) };
}

const requireJudge = (judge: QualifiedJudge) => {
  if (judge.judgeId === null) throw new EvidenceError([`no validated judge: ${judge.reason}`]);
  return judge;
};

/**
 * Selection over the newest smoke results of each config (eval:select). Refuses while any test
 * results exist, so they can't inform the choice, and unless every input qualifies.
 */
export async function selectFromEvidence(opts: {
  root?: string;
  lock: DatasetLock;
  validated: QualifiedJudge;
  at?: Date;
}): Promise<SelectionRecord> {
  const root = opts.root ?? ".";
  const judge = requireJudge(opts.validated);
  const all = await loadResults(root);
  const tests = all.filter(
    (e) => e.result.includesTest || (e.result.runs ?? []).some((r) => r.identity?.final),
  );
  if (tests.length)
    throw new EvidenceError(tests.map((e) => `${e.file}: test results; selection reads dev only`));
  const latest = new Map<string, Evidence>();
  for (const e of all)
    if (e.result.kind === "eval" && e.result.subset === "smoke" && e.result.config?.name)
      latest.set(e.result.config.name, e);
  const { selection, selectedIdentity } = decide(latest, opts.lock, judge, root);
  return {
    schema: 2,
    ...selection,
    at: (opts.at ?? new Date()).toISOString(),
    rule: SELECTION_RULE,
    lock: { datasetHash: opts.lock.datasetHash, testHash: opts.lock.testHash },
    ...("basis" in judge && { qualification: evaluationBasis(judge)! }),
    judge: {
      judgeId: judge.judgeId,
      rubric: judge.rubric,
      round: judge.round,
      agreementSha256: judge.agreementSha256,
    },
    sources: SELECTION_CONFIGS.map((config) => ({
      config,
      file: latest.get(config)!.file,
      sha256: latest.get(config)!.sha256,
    })),
    selectedIdentity,
  };
}

/**
 * eval/selection.json as the final evaluation may rely on it: committed, for this lock and the
 * validated judge, every source file unchanged and committed, and the same choice and identity
 * when the rule is run again on them. Throws with every problem otherwise.
 */
export async function verifySelection(opts: {
  root?: string;
  lock: DatasetLock;
  validated: QualifiedJudge;
}): Promise<{ record: SelectionRecord; sha256: string }> {
  const root = opts.root ?? ".";
  const file = path.join(root, SELECTION_FILE);
  if (!existsSync(file))
    throw new EvidenceError(["no eval/selection.json: run npm run eval:select"]);
  const record = JSON.parse(await readFile(file, "utf8")) as SelectionRecord;
  const problems: string[] = [];
  if (record.schema !== 2)
    throw new EvidenceError([`selection schema ${String(record.schema)}, not 2`]);
  if (uncommitted([file], root).length) problems.push("eval/selection.json isn't committed");
  const judge = requireJudge(opts.validated);
  problems.push(...basisProblems(record.qualification, judge));
  if (
    record.judge.judgeId !== judge.judgeId ||
    record.judge.agreementSha256 !== judge.agreementSha256
  )
    problems.push("made under another judge validation than the current one");
  if (!same(record.lock, { datasetHash: opts.lock.datasetHash, testHash: opts.lock.testHash }))
    problems.push("made for another dataset lock");
  const sources = new Map<string, Evidence>();
  for (const s of record.sources) {
    if (!existsSync(path.join(root, s.file))) {
      problems.push(`${s.file} is gone`);
      continue;
    }
    const ev = await readEvidence(s.file, root);
    if (ev.sha256 !== s.sha256) problems.push(`${s.file} changed since the selection`);
    sources.set(s.config, ev);
  }
  if (problems.length) throw new EvidenceError(problems);
  const again = decide(sources, opts.lock, judge, root);
  if (again.selection.chosen !== record.chosen || !same(again.selection.rows, record.rows))
    problems.push("the rule now gives another result on the same evidence");
  if (!same(again.selectedIdentity, record.selectedIdentity))
    problems.push("the selected identity doesn't follow from the evidence");
  if (problems.length) throw new EvidenceError(problems);
  return { record, sha256: (await fileSha256(file))! };
}
