// The blind-labeling session, driven by scripted input: nothing is ever assumed, every answer is
// checkpointed, stopping can't turn unfinished work into labels, and answers can be reviewed and
// corrected before submission. It reads no verdict and reaches no provider.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { judgeInputHash, type JudgeInput } from "../../src/lib/eval/judge";
import {
  decisionsOf,
  draftFile,
  draftProgress,
  LabelDraft,
  lockDraft,
  runLabeling,
  TUTORIAL,
  writeLabels,
  type LabelingIO,
} from "../../src/lib/eval/labeling-session";
import type { HumanLabel, LabelTask } from "../../src/lib/eval/labels";

const task = (id: string, keyPoints: string[], sentences: string[]): LabelTask => {
  const input: JudgeInput = {
    question: `Question of ${id}?`,
    keyPoints,
    answer: `Complete answer of ${id}, with \`SELECT 1;\`.`,
    sentences: sentences.map((text, i) => ({
      text,
      passages: [{ id: `S${i + 1}`, content: `Full passage for "${text}" of ${id}.` }],
    })),
  };
  return {
    id,
    itemId: `secret-item-${id}`,
    calibration:
      id === "t02" ? { keyPointFrom: "donor-item", sentence: 0, passageFrom: "donor-item" } : null,
    input,
    inputHash: judgeInputHash(input),
    reused: null,
  };
};
const tasks = [task("t01", ["K one", "K two"], ["First."]), task("t02", ["K three"], ["Second."])];
const TOTAL = 5; // 3 key points and 2 sentences

let dir: string;
let draft: string;

/** Plays `replies`, then a closed input; `null` closes it early, like Ctrl+C. */
function session(replies: (string | null)[]) {
  const out: string[] = [];
  const prompts: string[] = [];
  const queue = [...replies];
  const io: LabelingIO = {
    write: (text) => out.push(text),
    ask: async (prompt) => {
      prompts.push(prompt);
      const next = queue.shift();
      return next === undefined ? null : next;
    },
  };
  const submitted: HumanLabel[][] = [];
  const run = runLabeling({
    round: 2,
    tasks,
    draft,
    io,
    submit: async (labels) => {
      submitted.push(labels);
    },
    now: () => new Date("2026-11-02T00:00:00.000Z"),
  });
  return { run, out, prompts, submitted, text: () => out.join("") };
}
const saved = () => draftProgress(draft, tasks).answered;

beforeEach(() => {
  dir = mkdtempSync(path.join(os.tmpdir(), "labeling-"));
  draft = draftFile(2, dir);
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));

describe("before real labeling", () => {
  it("shows the tutorial first, and starts only on an explicit word", async () => {
    const s = session(["", "y", "start", null]);
    expect(await s.run).toBe("paused");
    expect(s.text()).toContain(TUTORIAL);
    expect(saved()).toBe(0); // the "y" before "start" answered nothing
  });

  it("uses unrelated examples, and both kinds of decision", () => {
    expect(TUTORIAL).toMatch(/bread/i);
    expect(TUTORIAL).not.toMatch(/postgres|index|sql table/i);
    expect(TUTORIAL).toMatch(/KEY POINT/);
    expect(TUTORIAL).toMatch(/SENTENCE SUPPORT/);
    expect(TUTORIAL).toMatch(/paraphrase/i);
    expect(TUTORIAL).toMatch(/code counts for key points/i);
    expect(TUTORIAL).toMatch(/your own\s+knowledge don't count/i);
  });

  it("says negatives measure coverage, and that time isn't scored", () => {
    expect(TUTORIAL).toMatch(/covers both outcomes/);
    expect(TUTORIAL).toMatch(/never add a "no" to\s+reach it/);
    expect(TUTORIAL).toMatch(/time isn't scored or checked/);
  });

  it("skips the tutorial on a resume, and keeps it one key away", async () => {
    await session(["start", "y", null]).run;
    const s = session(["t", null]);
    await s.run;
    expect(s.out[0]).not.toContain("How to label");
    expect(s.text()).toContain(TUTORIAL);
  });
});

describe("one decision at a time", () => {
  it("shows a key point with the question and the complete answer", async () => {
    const s = session(["start", null]);
    await s.run;
    expect(s.text()).toContain("Question of t01?");
    expect(s.text()).toContain("Complete answer of t01, with `SELECT 1;`.");
    expect(s.text()).toContain('KEY POINT K1: "K one"');
    expect(s.text()).toContain("Does the complete answer state this claim");
    expect(s.text()).not.toContain("K two");
  });

  it("shows a sentence with its own full cited passage, and no other", async () => {
    const s = session(["start", "y", "y", null]);
    await s.run;
    expect(s.text()).toContain("SENTENCE S1: First.");
    expect(s.text()).toContain('Full passage for "First." of t01.');
    expect(s.text()).not.toContain('Full passage for "Second."');
    expect(s.text()).toContain("stated in, or directly implied by, its own cited passages");
  });

  it("shows task and decision progress", async () => {
    const s = session(["start", "y", "n", "y", null]);
    await s.run;
    expect(s.text()).toContain("Task 1 of 2 (t01) · decision 1 of 3 in this task · 1 of 5 overall");
    expect(s.text()).toContain("Task 1 of 2 (t01) · decision 3 of 3 in this task · 3 of 5 overall");
    expect(s.text()).toContain("Task 2 of 2 (t02) · decision 1 of 2 in this task · 4 of 5 overall");
  });

  it("keeps the complete answer available on a sentence decision", async () => {
    const s = session(["start", "y", "y", "a", null]);
    await s.run;
    expect(s.text().split("Complete answer of t01").length).toBeGreaterThan(3);
  });

  it("never shows a calibration identity, item id, donor or verdict", async () => {
    const s = session(["start", "y", "y", "y", "y", "y", "list", "show t02", "submit"]);
    await s.run;
    expect(s.text()).not.toMatch(/calibration|secret-item|donor|verdict|judge/i);
  });
});

describe("nothing is assumed", () => {
  it.each([[""], ["   "], ["maybe"], ["yy"], ["ny"], ["1"], ["true"]])(
    "records nothing for %j",
    async (reply) => {
      const s = session(["start", reply, null]);
      await s.run;
      expect(saved()).toBe(0);
      expect(s.text()).toContain("Nothing was recorded");
    },
  );

  it("takes y, n, yes and no in any case", async () => {
    await session(["start", "Y", "no", "YES", "N", "y", null]).run;
    const draftState = new LabelDraft(draft, decisionsOf(tasks));
    expect(decisionsOf(tasks).map((d) => draftState.answer(d))).toEqual([
      true,
      false,
      true,
      false,
      true,
    ]);
  });

  it("offers no default in its prompt", async () => {
    const s = session(["start", null]);
    await s.run;
    expect(s.prompts.at(-1)).toBe("Answer y or n (? for options): ");
  });
});

describe("checkpoints", () => {
  it("saves each answer as it's given", async () => {
    await session(["start", "y", null]).run;
    expect(saved()).toBe(1);
    expect(readFileSync(draft, "utf8").trim().split("\n")).toHaveLength(1);
  });

  it("resumes at the next open decision, in the middle of a task", async () => {
    await session(["start", "y", null]).run;
    const s = session([null]);
    await s.run;
    expect(s.text()).toContain("1 answered so far");
    expect(s.text()).toContain('KEY POINT K2: "K two"');
  });

  it.each([
    ["a closed input", null],
    ["q", "q"],
  ])("treats %s as a pause, with nothing submitted", async (_, stop) => {
    const s = session(["start", "y", "n", stop]);
    expect(await s.run).toBe("paused");
    expect(s.submitted).toEqual([]);
    expect(s.text()).toContain("2 of 5 answers are saved, and nothing is submitted");
    expect(saved()).toBe(2);
  });

  it("survives a line cut short by a crash", async () => {
    await session(["start", "y", null]).run;
    writeFileSync(draft, readFileSync(draft, "utf8") + '{"task":"t01","inpu');
    const state = new LabelDraft(draft, decisionsOf(tasks));
    expect(state.answered).toBe(1);
    expect(state.ignored).toBe(1);
  });

  it("uses an answer only for its exact input", async () => {
    await session(["start", "y", "y", null]).run;
    const changed = [{ ...tasks[0]!, inputHash: "another-input" }, tasks[1]!];
    const state = new LabelDraft(draft, decisionsOf(changed));
    expect(state.answered).toBe(0);
    expect(state.ignored).toBe(2);
  });

  it("takes over a lock whose process is gone, and releases its own", () => {
    mkdirSync(path.dirname(draft), { recursive: true });
    writeFileSync(`${draft}.lock`, "2147483646"); // no such process
    const release = lockDraft(draft);
    expect(readFileSync(`${draft}.lock`, "utf8")).toBe(String(process.pid));
    release();
    expect(existsSync(`${draft}.lock`)).toBe(false);
  });

  it("refuses while another live session holds it", () => {
    const release = lockDraft(draft, process.ppid); // a process that's certainly alive
    expect(() => lockDraft(draft)).toThrow(/Another labeling session is running/);
    release();
  });
});

describe("review and submission", () => {
  const all = ["start", "y", "n", "y", "n", "y"];

  it("writes nothing until submit, and only after every decision has an answer", async () => {
    const s = session([...all, null]);
    expect(await s.run).toBe("paused");
    expect(s.submitted).toEqual([]);
    expect(s.text()).toContain("All 5 decisions have an answer. Nothing is submitted yet");
  });

  it("has no way to submit while a decision is open", async () => {
    const s = session(["start", "y", "submit", null]);
    expect(await s.run).toBe("paused");
    expect(s.submitted).toEqual([]);
    expect(saved()).toBe(1);
  });

  it("needs the word, not a keystroke", async () => {
    const s = session([...all, "s", "y", "", null]);
    expect(await s.run).toBe("paused");
    expect(s.submitted).toEqual([]);
  });

  it("submits complete labels, each for its exact input", async () => {
    const s = session([...all, "submit"]);
    expect(await s.run).toBe("submitted");
    expect(s.submitted[0]).toEqual([
      {
        task: "t01",
        inputHash: tasks[0]!.inputHash,
        key_points: [true, false],
        sentences: [true],
        labeledAt: "2026-11-02T00:00:00.000Z",
      },
      {
        task: "t02",
        inputHash: tasks[1]!.inputHash,
        key_points: [false],
        sentences: [true],
        labeledAt: "2026-11-02T00:00:00.000Z",
      },
    ]);
  });

  it("goes back to correct the previous decision, and the correction counts", async () => {
    const s = session(["start", "y", "b", "n", "n", "y", "n", "y", "submit"]);
    await s.run;
    expect(s.text()).toContain("Your answer so far: y");
    expect(s.submitted[0]![0]!.key_points).toEqual([false, false]);
  });

  it("lists your own answers, and shows one task again", async () => {
    const s = session([...all, "list", "show t02", null]);
    await s.run;
    expect(s.text()).toContain("t01   K1 y  K2 n   |   S1 y");
    expect(s.text()).toContain("t02   K1 n   |   S1 y");
    expect(s.text()).toContain("Question of t02?");
  });

  it("changes one decision in review, and the latest answer is the one submitted", async () => {
    const s = session([...all, "change t02 s1", "n", "submit"]);
    await s.run;
    expect(s.text()).toContain("Your answer so far: y");
    expect(s.submitted[0]![1]!.sentences).toEqual([false]);
    expect(saved()).toBe(TOTAL);
  });

  it("leaves a decision as it was when a change is abandoned", async () => {
    const s = session([...all, "change t01 k2", "", null]);
    await s.run;
    const state = new LabelDraft(draft, decisionsOf(tasks));
    expect(state.answer(decisionsOf(tasks)[1]!)).toBe(false);
  });

  it("resumes at the review once everything is answered", async () => {
    await session([...all, null]).run;
    const s = session(["submit"]);
    expect(await s.run).toBe("submitted");
  });

  it("explains an unknown review command, and an unknown decision", async () => {
    const s = session([...all, "change t01 Z9", "nonsense", null]);
    await s.run;
    expect(s.text()).toContain("t01 has no decision Z9");
    expect(s.text().split("submit            finish").length).toBeGreaterThan(2);
  });

  it("has nothing to do when no task is left", async () => {
    const out: string[] = [];
    const end = await runLabeling({
      round: 2,
      tasks: [],
      draft,
      submit: async () => {},
      io: { write: (t) => out.push(t), ask: async () => null },
    });
    expect(end).toBe("nothing-to-do");
  });
});

describe("what it writes and reads", () => {
  it("writes labels as one append, and refuses a task that already has one", () => {
    const file = path.join(dir, "labels.jsonl");
    const label = (id: string): HumanLabel => ({
      task: id,
      inputHash: "h",
      key_points: [true],
      sentences: [false],
      labeledAt: "t",
    });
    writeLabels(file, [label("t01"), label("t02")]);
    expect(readFileSync(file, "utf8").trim().split("\n")).toHaveLength(2);
    expect(() => writeLabels(file, [label("t03"), label("t01")])).toThrow(/already has a label/);
    expect(readFileSync(file, "utf8").trim().split("\n")).toHaveLength(2);
  });

  it("reports progress as counts, with no answer in it", async () => {
    await session(["start", "y", "n", null]).run;
    expect(draftProgress(draft, tasks)).toEqual({ decisions: TOTAL, answered: 2, ignored: 0 });
  });

  it("imports no provider, store or judge module", () => {
    const source = readFileSync("src/lib/eval/labeling-session.ts", "utf8");
    const imports = [...source.matchAll(/from "([^"]+)"/g)].map((m) => m[1]);
    expect(imports.sort()).toEqual(["./labels", "node:fs", "node:path"]);
    expect(source).not.toMatch(/fetch\(|setTimeout/); // no call, and no reading delay
  });

  it("keeps the draft in the private, gitignored folder", () => {
    expect(draftFile(2).split(path.sep).join("/")).toBe("notes/labeling/round-2-draft.jsonl");
    expect(readFileSync(".gitignore", "utf8")).toMatch(/^notes\/$/m);
  });
});
