import {
  appendFileSync,
  closeSync,
  existsSync,
  fsyncSync,
  mkdirSync,
  openSync,
  readFileSync,
  unlinkSync,
  writeFileSync,
  writeSync,
} from "node:fs";
import path from "node:path";
import { labelingView, type HumanLabel, type LabelTask } from "./labels";

// The interactive blind-labeling session (SPEC §5.4). It makes no provider call and reads no
// verdict: its only inputs are the tasks' grading inputs and the maintainer's own answers.
//
// Every answer is checkpointed on its own, to a private draft, the moment it's given. A draft is
// never a label: labels are written once, by an explicit `submit`, after every decision has an
// answer and the maintainer has had the chance to review and correct them. So stopping, at any point and
// in any way, leaves only unfinished work, which can't be mistaken for finished annotations.

/** Where a round's answers are checkpointed until they're submitted. Private: never committed. */
export const draftFile = (round: number, root = ".") =>
  path.join(root, "notes", "labeling", `round-${round}-draft.jsonl`);

export interface Decision {
  task: LabelTask;
  /** The task's place among those being labeled, from 1. */
  taskNumber: number;
  kind: "key_point" | "sentence";
  index: number;
  /** K1, K2…, S1, S2…: its name on screen and in the draft, counted from 1. */
  name: string;
}

/** Every decision of `tasks`, in order: each task's key points, then its sentences. */
export function decisionsOf(tasks: LabelTask[]): Decision[] {
  return tasks.flatMap((task, t) => [
    ...task.input.keyPoints.map((_, index): Decision => ({
      task,
      taskNumber: t + 1,
      kind: "key_point",
      index,
      name: `K${index + 1}`,
    })),
    ...task.input.sentences.map((_, index): Decision => ({
      task,
      taskNumber: t + 1,
      kind: "sentence",
      index,
      name: `S${index + 1}`,
    })),
  ]);
}

const decisionId = (d: { task: { id: string }; name: string }) => `${d.task.id}/${d.name}`;

/** One saved answer. The latest for a decision counts, so a correction is just another line. */
export interface DraftEntry {
  task: string;
  inputHash: string;
  decision: string;
  answer: boolean;
  at: string;
}

/**
 * A round's answers so far. Each is written and flushed to disk before the session moves on, so
 * losing the window, the process or the machine loses at most an answer being typed. An entry
 * counts only for its task's exact input; a line cut short by a crash is ignored.
 */
export class LabelDraft {
  readonly answers = new Map<string, DraftEntry>();
  /** Saved lines that can't be used: unreadable, or for another input or decision. */
  ignored = 0;

  constructor(
    private readonly file: string,
    private readonly decisions: Decision[],
  ) {
    if (!existsSync(file)) return;
    const known = new Map(decisions.map((d) => [decisionId(d), d]));
    for (const line of readFileSync(file, "utf8").split("\n")) {
      if (!line.trim()) continue;
      let entry: DraftEntry;
      try {
        entry = JSON.parse(line) as DraftEntry;
      } catch {
        this.ignored++;
        continue;
      }
      const decision = known.get(`${entry.task}/${entry.decision}`);
      if (decision?.task.inputHash !== entry.inputHash || typeof entry.answer !== "boolean") {
        this.ignored++;
        continue;
      }
      this.answers.set(decisionId(decision), entry);
    }
  }

  answer(decision: Decision): boolean | undefined {
    return this.answers.get(decisionId(decision))?.answer;
  }

  record(decision: Decision, answer: boolean, at: Date) {
    const entry: DraftEntry = {
      task: decision.task.id,
      inputHash: decision.task.inputHash,
      decision: decision.name,
      answer,
      at: at.toISOString(),
    };
    mkdirSync(path.dirname(this.file), { recursive: true });
    const fd = openSync(this.file, "a");
    try {
      writeSync(fd, JSON.stringify(entry) + "\n");
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    this.answers.set(decisionId(decision), entry);
  }

  /** The first decision with no answer, or null when all of them have one. */
  firstOpen(): number | null {
    const i = this.decisions.findIndex((d) => this.answer(d) === undefined);
    return i < 0 ? null : i;
  }

  get answered() {
    return this.decisions.filter((d) => this.answer(d) !== undefined).length;
  }

  /** The finished labels, or null while any decision of any task has no answer. */
  labels(): HumanLabel[] | null {
    if (this.firstOpen() !== null) return null;
    const tasks = [...new Map(this.decisions.map((d) => [d.task.id, d.task])).values()];
    return tasks.map((task) => {
      const own = this.decisions.filter((d) => d.task.id === task.id);
      const answers = (kind: Decision["kind"]) =>
        own.filter((d) => d.kind === kind).map((d) => this.answer(d)!);
      return {
        task: task.id,
        inputHash: task.inputHash,
        key_points: answers("key_point"),
        sentences: answers("sentence"),
        // The moment its last answer was given or corrected.
        labeledAt: own
          .map((d) => this.answers.get(decisionId(d))!.at)
          .sort()
          .at(-1)!,
      };
    });
  }
}

/**
 * Only one session may hold a round's draft. A lock left by a process that's gone is taken over,
 * since a window can always be closed without any cleanup. Returns the release.
 */
export function lockDraft(file: string, pid = process.pid): () => void {
  const lock = `${file}.lock`;
  mkdirSync(path.dirname(lock), { recursive: true });
  if (existsSync(lock)) {
    const holder = Number(readFileSync(lock, "utf8").trim());
    let alive = false;
    try {
      process.kill(holder, 0);
      alive = holder !== pid;
    } catch {
      alive = false;
    }
    if (alive) throw new Error(`Another labeling session is running (process ${holder}).`);
    unlinkSync(lock);
  }
  writeFileSync(lock, String(pid), { flag: "wx" });
  return () => {
    if (existsSync(lock)) unlinkSync(lock);
  };
}

/** How the session talks to the person. `ask` resolves to null when the input is closed. */
export interface LabelingIO {
  write(text: string): void;
  ask(prompt: string): Promise<string | null>;
}

export const TUTORIAL = [
  "How to label",
  "",
  "You decide two kinds of thing, one at a time. Use only what's on the screen, never what you",
  "know from elsewhere. These examples are about something else entirely.",
  "",
  'Example answer: "Store the bread at room temperature for two days. Freezing it keeps it for',
  'a month. `FREEZE bread;`"',
  "",
  "1. KEY POINT: does the complete answer state this claim, without contradicting it?",
  "   The complete answer counts, code included, and paraphrase is fine.",
  '   Key point "Bread can be frozen for a month"            -> y: the answer states it.',
  '   Key point "Bread can be kept for 30 days in a freezer" -> y: the same claim, paraphrased.',
  '   Key point "The command is FREEZE bread"                -> y: code counts for key points.',
  '   Key point "Bread must be refrigerated"                 -> n: the answer never says so.',
  '   Key point "Bread lasts a week at room temperature"     -> n: the answer contradicts it.',
  "",
  "2. SENTENCE SUPPORT: is every factual claim in this sentence stated in, or directly implied",
  "   by, the passages this sentence cites? Other passages, the rest of the answer and your own",
  "   knowledge don't count. A sentence with no cited passage is n.",
  '   Sentence "Freezing it keeps it for a month."',
  '     Cited passage "Frozen bread stays good for 30 days."   -> y: it follows from the passage.',
  '     Cited passage "Bread is made of flour and water."      -> n: true or not, not stated here.',
  '   Sentence "Freezing it keeps it for a month and improves the taste."',
  '     Cited passage "Frozen bread stays good for 30 days."   -> n: one claim has no support.',
  "",
  'Answer each decision on its own merits. Round pass rules need some human "no" labels, but',
  'that measures whether the set covers both outcomes. It isn\'t a target: never add a "no" to',
  "reach it, and never avoid one. Take the time you need; time isn't scored or checked.",
  "",
  "Nothing is ever assumed: Enter alone records nothing, and every decision needs y or n. Every",
  "answer is saved as you give it, so you can stop whenever you like and carry on later. Nothing",
  "counts until you've reviewed your answers and typed submit.",
].join("\n");

const COMMANDS = [
  "  y or n   answer this decision",
  "  a        show the complete answer again",
  "  b        go back to the previous decision",
  "  ?        show this list; t shows the tutorial",
  "  q        stop for now (everything answered so far is saved)",
].join("\n");

const REVIEW_COMMANDS = [
  "  list              your answers, task by task",
  "  show t05          one task's question, answer and your decisions",
  "  change t05 S2     look at one decision again and answer it",
  "  submit            finish: this writes your labels",
  "  q                 stop for now (everything is saved; nothing is submitted)",
].join("\n");

const indent = (text: string) => `  ${text.replace(/\n/g, "\n  ")}`;
const yesNo = (answer: boolean | undefined) => (answer === undefined ? "-" : answer ? "y" : "n");

/** A decision as it's shown: its progress, what it asks, and everything needed to answer it. */
function decisionText(decision: Decision, position: number, total: number, taskCount: number) {
  const view = labelingView(decision.task);
  const own = decisionsInTask(decision.task);
  const number =
    decision.kind === "key_point" ? decision.index + 1 : own.keyPoints + decision.index + 1;
  const lines = [
    "",
    `==== Task ${decision.taskNumber} of ${taskCount} (${decision.task.id}) · decision ${number} of ${own.total} in this task · ${position} of ${total} overall ====`,
    "",
    `Question: ${view.question}`,
  ];
  if (decision.kind === "key_point") {
    if (view.answer !== null) lines.push("", "Complete answer, as shown:", indent(view.answer));
    else lines.push("", "The answer's sentences:", ...view.sentences.map((s) => indent(s.text)));
    lines.push(
      "",
      `KEY POINT ${decision.name}: "${view.keyPoints[decision.index]}"`,
      "Does the complete answer state this claim, without contradicting it?",
    );
  } else {
    const sentence = view.sentences[decision.index]!;
    lines.push("", `SENTENCE ${decision.name}: ${sentence.text}`, "");
    if (!sentence.passages.length) lines.push("This sentence cites no passage.");
    for (const p of sentence.passages)
      lines.push(`--- its cited passage ${p.id} ---`, indent(p.content), "");
    lines.push(
      "Is every factual claim in this sentence stated in, or directly implied by, its own cited passages?",
    );
  }
  return lines.join("\n");
}

const decisionsInTask = (task: LabelTask) => ({
  keyPoints: task.input.keyPoints.length,
  total: task.input.keyPoints.length + task.input.sentences.length,
});

export interface LabelingOptions {
  round: number;
  /** The tasks still to label, in order. */
  tasks: LabelTask[];
  draft: string;
  io: LabelingIO;
  /** Writes the finished labels. Called once, with every decision answered. */
  submit: (labels: HumanLabel[]) => Promise<void>;
  /** Shown first, for a restarted round. */
  intro?: string;
  now?: () => Date;
}

export type LabelingEnd = "submitted" | "paused" | "nothing-to-do";

/**
 * Runs the session: the tutorial on a first start, then each open decision, then the review, until
 * `submit`. A closed input (Ctrl+C, a closed window) is a pause: what's saved stays saved.
 */
export async function runLabeling(opts: LabelingOptions): Promise<LabelingEnd> {
  const { io, tasks } = opts;
  const now = opts.now ?? (() => new Date());
  if (!tasks.length) {
    io.write(`Round ${opts.round} has nothing left to label.\n`);
    return "nothing-to-do";
  }
  const decisions = decisionsOf(tasks);
  const firstStart = !existsSync(opts.draft);
  const draft = new LabelDraft(opts.draft, decisions);
  const paused = () => {
    io.write(
      `\nStopped. ${draft.answered} of ${decisions.length} answers are saved, and nothing is ` +
        "submitted. Run the same command to carry on from here.\n",
    );
    return "paused" as const;
  };
  if (opts.intro) io.write(`${opts.intro}\n\n`);
  io.write(
    `Round ${opts.round}: ${tasks.length} task(s), ${decisions.length} decision(s), ` +
      `${draft.answered} answered so far.\n`,
  );
  if (draft.ignored)
    io.write(`${draft.ignored} saved line(s) didn't match this round's tasks, and weren't used.\n`);
  if (firstStart) {
    io.write(`\n${TUTORIAL}\n\n`);
    for (;;) {
      const reply = await io.ask('Type "start" when you\'re ready, or q to stop: ');
      if (reply === null) return paused();
      const word = reply.trim().toLowerCase();
      if (word === "start") break;
      if (word === "q") return paused();
    }
  }

  /** Asks one decision until it's answered. Returns the move the person chose. */
  const ask = async (i: number): Promise<"answered" | "back" | "stop"> => {
    const decision = decisions[i]!;
    const show = () => {
      io.write(decisionText(decision, i + 1, decisions.length, tasks.length) + "\n");
      const current = draft.answer(decision);
      if (current !== undefined) io.write(`Your answer so far: ${yesNo(current)}\n`);
    };
    show();
    for (;;) {
      const reply = await io.ask("Answer y or n (? for options): ");
      if (reply === null) return "stop";
      const word = reply.trim().toLowerCase();
      if (word === "y" || word === "yes" || word === "n" || word === "no") {
        draft.record(decision, word.startsWith("y"), now());
        return "answered";
      }
      if (word === "q") return "stop";
      if (word === "b") return "back";
      if (word === "t") io.write(`\n${TUTORIAL}\n`);
      else if (word === "?") io.write(`${COMMANDS}\n`);
      else if (word === "a") {
        const view = labelingView(decision.task);
        io.write(
          view.answer !== null
            ? `\nComplete answer, as shown:\n${indent(view.answer)}\n`
            : `\n${view.sentences.map((s) => indent(s.text)).join("\n")}\n`,
        );
      } else io.write("Nothing was recorded. Type y or n, or ? for options.\n");
    }
  };

  const answerOpen = async (): Promise<"done" | "stop"> => {
    let i = draft.firstOpen();
    while (i !== null) {
      const move = await ask(i);
      if (move === "stop") return "stop";
      if (move === "back") i = Math.max(0, i - 1);
      else i = draft.firstOpen();
    }
    return "done";
  };

  const taskLine = (task: LabelTask) => {
    const own = decisions.filter((d) => d.task.id === task.id);
    const part = (kind: Decision["kind"]) =>
      own
        .filter((d) => d.kind === kind)
        .map((d) => `${d.name} ${yesNo(draft.answer(d))}`)
        .join("  ");
    return `${task.id}   ${part("key_point")}   |   ${part("sentence")}`;
  };

  if ((await answerOpen()) === "stop") return paused();

  // ---- Review: every decision has an answer. Nothing counts until `submit`. -----------------
  io.write(
    `\nAll ${decisions.length} decisions have an answer. Nothing is submitted yet: review them first if you like.\n${REVIEW_COMMANDS}\n`,
  );
  for (;;) {
    const reply = await io.ask("Review> ");
    if (reply === null) return paused();
    const [word = "", ...rest] = reply.trim().split(/\s+/);
    const command = word.toLowerCase();
    const task = tasks.find((t) => t.id === rest[0]?.toLowerCase());
    if (command === "submit") {
      const labels = draft.labels();
      if (!labels) {
        io.write("Some decisions still have no answer, so nothing was submitted.\n");
        continue;
      }
      await opts.submit(labels);
      io.write(`\nSubmitted ${labels.length} task(s).\n`);
      return "submitted";
    }
    if (command === "q") return paused();
    if (command === "list") {
      io.write(`${tasks.map(taskLine).join("\n")}\n`);
    } else if (command === "show" && task) {
      const view = labelingView(task);
      io.write(`\nQuestion: ${view.question}\n`);
      if (view.answer !== null) io.write(`Complete answer, as shown:\n${indent(view.answer)}\n`);
      io.write(`${taskLine(task)}\n`);
    } else if (command === "change" && task) {
      const i = decisions.findIndex(
        (d) => d.task.id === task.id && d.name === rest[1]?.toUpperCase(),
      );
      if (i < 0) io.write(`${task.id} has no decision ${rest[1] ?? ""}.\n`);
      else if ((await ask(i)) === "stop") return paused();
    } else io.write(`${REVIEW_COMMANDS}\n`);
  }
}

/** What a draft file holds, for a progress check: counts only, never an answer. */
export function draftProgress(file: string, tasks: LabelTask[]) {
  const decisions = decisionsOf(tasks);
  const draft = new LabelDraft(file, decisions);
  return { decisions: decisions.length, answered: draft.answered, ignored: draft.ignored };
}

/** Appends finished labels as one write, after checking none of those tasks has a label yet. */
export function writeLabels(file: string, labels: HumanLabel[]) {
  const existing = existsSync(file) ? readFileSync(file, "utf8") : "";
  for (const label of labels)
    if (existing.includes(`"task":"${label.task}"`))
      throw new Error(`${label.task} already has a label. Nothing was written.`);
  appendFileSync(file, labels.map((l) => JSON.stringify(l) + "\n").join(""));
}
