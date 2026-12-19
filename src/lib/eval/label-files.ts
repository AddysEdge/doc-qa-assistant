import { execFileSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { appendFile, mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { isAnswerable, sha256, type EvalItem } from "./dataset";
import { judgeInputHash } from "./judge";
import { voidedRounds, type HumanLabel, type LabelPacket } from "./labels";

// The blind-label files, one directory per validation round: eval/labels/round-N/ holds
// packet.json, labels.jsonl (the maintainer's labels), and agreement.json/.md once compared. `root` is
// the repository; tests point it at a scratch repository.

export const LABELS_DIR = "eval/labels";

export function roundPaths(round: number, root = ".") {
  const dir = path.join(root, LABELS_DIR, `round-${round}`);
  return {
    dir,
    packet: path.join(dir, "packet.json"),
    labels: path.join(dir, "labels.jsonl"),
    agreement: path.join(dir, "agreement.json"),
    agreementMarkdown: path.join(dir, "agreement.md"),
    /** The round's parser-policy amendment, if any (otherwise its verdicts are read by strict-1). */
    parserPolicy: path.join(dir, "parser-policy.json"),
    /** The round's judge transitions, numbered from 1 and only ever added (judge-binding.ts). */
    judgeTransition: (sequence: number) => path.join(dir, `judge-transition-${sequence}.json`),
  };
}

/** The sha256 of a text file as committed (line endings normalized), or null if it's absent. */
export async function fileSha256(file: string): Promise<string | null> {
  if (!existsSync(file)) return null;
  return sha256((await readFile(file, "utf8")).replace(/\r\n/g, "\n"));
}

const gitIn =
  (root: string) =>
  (...args: string[]) =>
    execFileSync("git", ["-C", root, ...args], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    });

const repoPath = (file: string, root: string) =>
  path.relative(root, file).split(path.sep).join("/");

/**
 * The files that aren't committed: untracked, or with uncommitted changes. Evidence counts only
 * once it's committed, so it provably came first. Two git calls, however many files.
 */
export function uncommitted(files: string[], root = "."): string[] {
  if (!files.length) return [];
  const rel = files.map((f) => repoPath(f, root));
  const git = gitIn(root);
  const lines = (out: string) => out.split(/\r?\n/).filter(Boolean);
  // Porcelain lines are "XY path", and X may be a space, so the output isn't trimmed.
  const dirty = new Set(lines(git("status", "--porcelain", "--", ...rel)).map((l) => l.slice(3)));
  const tracked = new Set(lines(git("ls-files", "--", ...rel)));
  return files.filter((_, i) => dirty.has(rel[i]!) || !tracked.has(rel[i]!));
}

/** The commit that last changed `file` if it's committed (see uncommitted), otherwise null. */
export function committedFile(file: string, root = "."): string | null {
  if (uncommitted([file], root).length) return null;
  return gitIn(root)("log", "-1", "--format=%H", "--", repoPath(file, root)).trim() || null;
}

/** The rounds that have a packet, in order. */
export async function listRounds(root = "."): Promise<number[]> {
  const dir = path.join(root, LABELS_DIR);
  if (!existsSync(dir)) return [];
  return (await readdir(dir))
    .map((name) => /^round-(\d+)$/.exec(name)?.[1])
    .filter((n): n is string => n !== undefined)
    .map(Number)
    .filter((n) => existsSync(roundPaths(n, root).packet))
    .sort((a, b) => a - b);
}

export async function loadPacket(round: number, root = "."): Promise<LabelPacket | null> {
  const file = roundPaths(round, root).packet;
  return existsSync(file) ? (JSON.parse(await readFile(file, "utf8")) as LabelPacket) : null;
}

/** Writes a new round's packet. A round's packet is never replaced: labels may depend on it. */
export async function savePacket(packet: LabelPacket, root = ".") {
  const paths = roundPaths(packet.round, root);
  if (existsSync(paths.packet)) throw new Error(`${paths.packet} already exists`);
  await mkdir(paths.dir, { recursive: true });
  await writeFile(paths.packet, JSON.stringify(packet, null, 2) + "\n", { flag: "wx" });
}

export async function loadLabels(round: number, root = "."): Promise<HumanLabel[]> {
  const file = roundPaths(round, root).labels;
  if (!existsSync(file)) return [];
  return (await readFile(file, "utf8"))
    .split(/\r?\n/)
    .filter((l) => l.trim())
    .map((l) => JSON.parse(l) as HumanLabel);
}

export async function appendLabel(round: number, label: HumanLabel, root = ".") {
  await appendFile(roundPaths(round, root).labels, JSON.stringify(label) + "\n");
}

export interface RoundFiles {
  round: number;
  packet: LabelPacket;
  /** This round's own labels file; reused labels stay in the round where they were made. */
  labels: HumanLabel[];
}

export async function loadRounds(root = "."): Promise<RoundFiles[]> {
  const rounds: RoundFiles[] = [];
  for (const round of await listRounds(root)) {
    rounds.push({
      round,
      packet: (await loadPacket(round, root))!,
      labels: await loadLabels(round, root),
    });
  }
  return rounds;
}

/**
 * Each task's label, keyed to this round's task ids: from this round's file, or for a reused
 * task, from the round where that input was labeled. The first label for a task counts.
 */
export function resolveLabels(round: RoundFiles, earlier: RoundFiles[]): HumanLabel[] {
  const first = (labels: HumanLabel[], task: string) => labels.find((l) => l.task === task);
  return round.packet.tasks.flatMap((t) => {
    const source = t.reused ? earlier.find((r) => r.round === t.reused!.round) : round;
    const label = source && first(source.labels, t.reused?.task ?? t.id);
    return label ? [{ ...label, task: t.id }] : [];
  });
}

/**
 * Tasks the maintainer still has to label in this round: not reused, and no label for their input. A
 * restarted round reuses nothing, so all of its tasks start here.
 */
export function tasksToLabel(round: RoundFiles) {
  return round.packet.tasks.filter(
    (t) => !t.reused && !round.labels.some((l) => l.task === t.id && l.inputHash === t.inputHash),
  );
}

/**
 * Whether a round's labeling is closed: its packet, and every label file it draws on, is
 * committed, and every task has a label for exactly its input. Until then nothing is released.
 */
export function labelingProblems(round: RoundFiles, earlier: RoundFiles[], root = "."): string[] {
  const problems: string[] = [];
  const labels = new Map(resolveLabels(round, earlier).map((l) => [l.task, l]));
  for (const t of round.packet.tasks) {
    const label = labels.get(t.id);
    if (!label) problems.push(`${t.id} has no label`);
    else if (label.inputHash !== t.inputHash || t.inputHash !== judgeInputHash(t.input))
      problems.push(`${t.id}'s label is for a different input`);
    // A restarted round needs fresh annotations: one made before it existed was copied in.
    else if (round.packet.restarts && label.labeledAt < round.packet.createdAt)
      problems.push(`${t.id}'s label is older than the round that needs a fresh one`);
  }
  const files = [
    roundPaths(round.round, root).packet,
    ...new Set(
      round.packet.tasks.map((t) => roundPaths(t.reused?.round ?? round.round, root).labels),
    ),
  ];
  for (const file of uncommitted(files, root)) problems.push(`commit ${file}`);
  return problems;
}

/** Whether a round's agreement exists and failed. Its file is written once, and verified later. */
const agreementFailed = (round: number, root: string) => {
  const file = roundPaths(round, root).agreement;
  if (!existsSync(file)) return false;
  const record = JSON.parse(readFileSync(file, "utf8")) as { report?: { passes?: boolean } };
  return record.report?.passes !== true;
};

/**
 * Items whose per-item judge results stay out of results files and logs: every candidate for a
 * blind label (answerable dev items), from before any packet exists. An item is released only as
 * a real task of a round whose labeling is closed (see labelingProblems), and that didn't fail
 * agreement: a failed round's inputs may yet need fresh labels, and a replaced round's do. So
 * nothing a finished round did can release a task that's waiting for an annotation. Unlabeled
 * candidates, calibration items included, stay sealed for any later revalidation.
 */
export async function sealedItems(items: EvalItem[], root = "."): Promise<Set<string>> {
  const rounds = await loadRounds(root);
  const voided = voidedRounds(rounds.map((r) => r.packet));
  const released = new Set<string>();
  rounds.forEach((round, n) => {
    if (voided.has(round.round) || agreementFailed(round.round, root)) return;
    if (labelingProblems(round, rounds.slice(0, n), root).length) return;
    for (const t of round.packet.tasks) if (!t.calibration) released.add(t.itemId);
  });
  return new Set(
    items
      .filter((i) => i.split === "dev" && isAnswerable(i.type) && !released.has(i.id))
      .map((i) => i.id),
  );
}
