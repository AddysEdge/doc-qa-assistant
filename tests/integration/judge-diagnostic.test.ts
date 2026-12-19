// The judge-reply diagnostic with fake providers on the test database: replies classified by
// structure only, captured privately with their exact text, the per-item and shared limits (no
// provider or malformed-reply retry gets through), the paid stop, cancellation, accounting, and
// no judgment saved.
import { execFileSync } from "node:child_process";
import { mkdtemp, readdir, readFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { LedgerBudget } from "../../src/lib/cost/ledger";
import { pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard, stackBudgets } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import {
  judgeAnswer,
  judgeId,
  judgeInputHash,
  RUBRIC_V2,
  type Judge,
  type JudgeInput,
  type JudgeReply,
} from "../../src/lib/eval/judge";
import {
  CAPTURE_ROOT,
  classifyReply,
  runJudgeDiagnostic,
  saveCapture,
  type CapturedReply,
  type DiagnosticTarget,
} from "../../src/lib/eval/judge-diagnostic";
import type { ChatRequest, ChatResult } from "../../src/lib/llm/chat";
import { ProviderError } from "../../src/lib/llm/errors";
import { createFakeChat } from "../helpers/fake-chat";

let pool: pg.Pool;

const input: JudgeInput = {
  question: "How do I build an index without blocking writes?",
  keyPoints: ["Use CREATE INDEX CONCURRENTLY", "Writes continue"],
  answer:
    "- Use `CREATE INDEX CONCURRENTLY` [S1].\n\n```\nCREATE INDEX CONCURRENTLY i ON t (c);\n```",
  sentences: [
    {
      text: "Use `CREATE INDEX CONCURRENTLY` [S1].",
      passages: [{ id: "S1", content: "Passage." }],
    },
  ],
};
const VERDICT = JSON.stringify({
  rubric: "v2",
  key_points: [
    { index: 0, present: true },
    { index: 1, present: false },
  ],
  sentences: [{ index: 0, supported: true }],
});
const MARKER = "MARKER-ZX81";

describe("classifyReply: structure, never content", () => {
  it.each([
    ["the exact verdict", VERDICT, "valid"],
    ["a lowercase json fence", `\`\`\`json\n${VERDICT}\n\`\`\``, "valid"],
    ["nothing", "  \n ", "empty"],
    ["prose before the JSON", `${MARKER} Here is my grading:\n${VERDICT}`, "prose_around_json"],
    ["prose after the JSON", `${VERDICT}\n${MARKER} That's all.`, "prose_around_json"],
    ["a fence the parser doesn't strip", `\`\`\`JSON\n${VERDICT}\n\`\`\``, "fenced_json_variant"],
    [
      "a fenced verdict with prose after it",
      `\`\`\`json\n${VERDICT}\n\`\`\`\n${MARKER}`,
      "prose_around_json",
    ],
    [
      "broken JSON",
      '{"rubric":"v2","key_points":[{"index":0,"present":true},]}',
      "invalid_json_syntax",
    ],
    ["two objects", `${VERDICT}\n${VERDICT}`, "multiple_json_objects"],
    ["prose only", `${MARKER} I can't grade this.`, "no_json_object"],
    ["JSON of the wrong shape", '{"rubric":"v2"}', "wrong_shape"],
  ])("%s", (_, text, category) => {
    const s = classifyReply(text, input, RUBRIC_V2);
    expect(s.category).toBe(category);
    expect(JSON.stringify(s)).not.toContain(MARKER);
    expect(JSON.stringify(s)).not.toMatch(/present|supported/);
  });

  it("measures what surrounds an embedded object, and whether the object alone has the verdict's shape", () => {
    const s = classifyReply(`Note.\n${VERDICT}\nDone.`, input, RUBRIC_V2);
    expect(s).toMatchObject({
      category: "prose_around_json",
      charsBefore: 5,
      charsAfter: 5,
      objectHasVerdictShape: true,
      topLevelObjects: 1,
    });
    expect(classifyReply("```JSON\n{}\n```", input, RUBRIC_V2)).toMatchObject({
      category: "fenced_json_variant",
      fenceTags: ["JSON", ""],
      objectHasVerdictShape: false,
    });
  });
});

type Step = string | ProviderError | Partial<ChatResult>;
function scripted(steps: Step[]) {
  return createFakeChat((_: ChatRequest, call: number): Partial<ChatResult> => {
    const step = steps[Math.min(call, steps.length) - 1]!;
    if (step instanceof ProviderError) throw step;
    return typeof step === "string" ? { text: step, blocks: ["thinking", "text"] } : step;
  });
}
const status = (code: number) =>
  new ProviderError(`Anthropic returned ${code}`, code, code === 429 || code >= 500);

let tag = 0;
async function setup(steps: Step[], targets = 2, shared = 2) {
  const budget = `judge-diag-${++tag}`;
  await LedgerBudget.create(pool, budget, 5);
  const fake = scripted(steps);
  const judge: Judge = { chat: fake.chat, rubric: RUBRIC_V2 };
  const list: DiagnosticTarget[] = Array.from({ length: targets }, (_, i) => {
    const each = { ...input, question: `${input.question} (${i})` };
    return { itemId: `i${i}`, input: each, inputHash: judgeInputHash(each) };
  });
  const saved: CapturedReply[] = [];
  const run = (signal?: AbortSignal) =>
    runJudgeDiagnostic(list, {
      judge,
      runId: "run-x",
      budgetFor: () => stackBudgets([new SpendGuard(0.6), new LedgerBudget(pool, budget)]),
      priceOf: pricingFor,
      limits: { maxGenerationCalls: shared, maxTokenCountCalls: shared, stopOnStatus: [402, 429] },
      save: async (r) => {
        saved.push(r);
      },
      ...(signal && { signal }),
    });
  return { fake, judge, list, saved, run, ledger: () => LedgerBudget.status(pool, budget) };
}

const judgmentRows = async () =>
  (await pool.query<{ n: number }>("SELECT count(*)::int AS n FROM eval_judgments")).rows[0]!.n;

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 4 });
  const { rows } = await pool.query<{ db: string }>("SELECT current_database() AS db");
  if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
  await pool.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
  const client = await pool.connect();
  try {
    await runMigrations(client, path.resolve("db/migrations"));
  } finally {
    client.release();
  }
});

afterAll(async () => {
  await pool?.end();
});

describe("runJudgeDiagnostic", () => {
  it("captures each reply's exact text and its context, and reports structure only", async () => {
    const reply = `${MARKER} Grading below.\n${VERDICT}`;
    const { run, saved, judge, list, ledger } = await setup([reply]);
    const before = await judgmentRows();
    const result = await run();
    expect(saved).toHaveLength(2);
    expect(saved[0]).toMatchObject({
      attempt: 1,
      text: reply,
      runId: "run-x",
      itemId: "i0",
      judgeId: judgeId(judge),
      inputHash: list[0]!.inputHash,
      stopReason: "end_turn",
      servedBy: "claude-opus-5-5",
      blocks: ["thinking", "text"],
      parseProblem: "not JSON",
    });
    expect(saved[0]!.usage).toEqual([
      expect.objectContaining({ inputTokens: 1000, outputTokens: 100 }),
    ]);
    expect(saved[0]!.costUsd).toBeGreaterThan(0);
    const report = JSON.stringify(result);
    expect(report).not.toContain(MARKER);
    expect(report).not.toMatch(/"present"|"supported"|Grading below/);
    expect(result.items.map((i) => [i.status, i.replies[0]!.structure.category, i.error])).toEqual([
      ["replied", "prose_around_json", null],
      ["replied", "prose_around_json", null],
    ]);
    // Nothing saved as a judgment; every call accounted for, nothing left reserved.
    expect(await judgmentRows()).toBe(before);
    expect(await ledger()).toMatchObject({ reservedUsd: 0, openReservations: 0, settledCalls: 4 });
  });

  it("allows one generation call and one token count per item: a malformed reply gets no retry", async () => {
    const { run, fake, ledger } = await setup(["not json at all"]);
    const result = await run();
    expect(fake.stats.generates).toBe(2);
    expect(fake.stats.counts).toBe(2);
    expect(result.calls).toEqual({ generation: 2, tokenCount: 2 });
    expect(result.items.map((i) => i.calls)).toEqual([
      { generation: 1, tokenCount: 1 },
      { generation: 1, tokenCount: 1 },
    ]);
    expect(result.stoppedBy).toBeNull();
    expect(await ledger()).toMatchObject({ reservedUsd: 0, openReservations: 0, settledCalls: 4 });
  });

  it("allows no provider retry either: a 503 is recorded, and the next item still runs", async () => {
    const { run, fake } = await setup([status(503), VERDICT]);
    const result = await run();
    expect(fake.stats.generates).toBe(2); // i0's 503 (no retry), then i1
    expect(result.items[0]).toMatchObject({
      status: "error",
      replies: [],
      calls: { generation: 1 },
    });
    expect(result.items[0]!.error).toMatch(
      /ProviderError: Anthropic returned 503 \(no retry: one call per item\)/,
    );
    expect(result.items[1]).toMatchObject({ status: "replied" });
    expect(result.items[1]!.replies[0]!.structure.category).toBe("valid");
  });

  it("holds the shared ceiling: a third item is left unattempted", async () => {
    const { run, fake } = await setup([VERDICT], 3, 2);
    const result = await run();
    expect(fake.stats.generates).toBe(2);
    expect(result.items.map((i) => i.status)).toEqual(["replied", "replied", "unattempted"]);
    expect(result.stoppedBy).toMatch(/ceiling of 2 generation call/);
  });

  it("ends on the first paid 402", async () => {
    const { run, fake } = await setup([status(402)]);
    const result = await run();
    expect(fake.stats.generates).toBe(1);
    expect(result.items.map((i) => i.status)).toEqual(["error", "unattempted"]);
    expect(result.stoppedBy).toMatch(/402, which ends this run/);
  });

  it("sends nothing once cancelled", async () => {
    const { run, fake, saved, ledger } = await setup([VERDICT]);
    const controller = new AbortController();
    controller.abort();
    const result = await run(controller.signal);
    expect(fake.stats.counts + fake.stats.generates).toBe(0);
    expect(saved).toHaveLength(0);
    expect(result).toMatchObject({
      stoppedBy: "cancelled",
      calls: { generation: 0, tokenCount: 0 },
    });
    expect(await ledger()).toMatchObject({ spentUsd: 0, reservedUsd: 0 });
  });

  it("stops on a cost it can't account for, and the ledger stops with it", async () => {
    const { run, ledger } = await setup([{ text: VERDICT, usage: [] }]);
    const result = await run();
    expect(result.stoppedBy).toMatch(/accounting_error|Can't account/);
    expect(result.items.map((i) => i.status)).toEqual(["error", "unattempted"]);
    expect((await ledger())!.stoppedReason).not.toBeNull();
  });
});

describe("the production judge and the capture", () => {
  it("returns the same verdict and calls with or without a capture", async () => {
    const judgeOf = () => ({ chat: scripted(["not json", VERDICT]).chat, rubric: RUBRIC_V2 });
    const deps = { budget: new SpendGuard(1), priceOf: pricingFor };
    const plain = await judgeAnswer(input, { ...deps, judge: judgeOf() });
    const replies: JudgeReply[] = [];
    const captured = await judgeAnswer(input, {
      ...deps,
      budget: new SpendGuard(1),
      judge: judgeOf(),
      capture: (r) => {
        replies.push(r);
      },
    });
    expect(captured.verdict).toEqual(plain.verdict);
    expect(captured.attempts).toBe(plain.attempts);
    expect(captured.generationAttempts).toBe(plain.generationAttempts);
    expect(replies.map((r) => [r.attempt, r.parseProblem])).toEqual([
      [1, "not JSON"],
      [2, null],
    ]);
  });
});

describe("private captures", () => {
  it("go under notes/, which git ignores, and are never overwritten", async () => {
    expect(CAPTURE_ROOT.split(path.sep)[0]).toBe("notes");
    const ignored = execFileSync(
      "git",
      ["check-ignore", path.join(CAPTURE_ROOT, "x", "i0-attempt-1.json")],
      { encoding: "utf8" },
    );
    expect(ignored.trim()).not.toBe("");
    const dir = await mkdtemp(path.join(os.tmpdir(), "judge-capture-"));
    const reply = {
      attempt: 1,
      text: MARKER,
      stopReason: "end_turn",
      servedBy: "m",
      usage: [],
      countedInputTokens: 1,
      countMs: 1,
      generationMs: 1,
      costUsd: 0,
      reservationUsd: 0,
      parseProblem: "not JSON",
      capturedAt: "t",
      runId: "r",
      itemId: "i0",
      judgeId: "j",
      inputHash: "h",
    } satisfies CapturedReply;
    const file = await saveCapture(dir, reply);
    expect(JSON.parse(await readFile(file, "utf8"))).toEqual(reply);
    await expect(saveCapture(dir, reply)).rejects.toThrow(/EEXIST/);
    expect(await readdir(dir)).toEqual(["i0-attempt-1.json"]);
  });
});
