// An annotation restart end to end, on the test database with fake providers: Phase A and
// calibration verdicts from a schema judge, a failed round, the restart, labels through the real
// session, and agreement, with not one provider call after the verdicts exist. Then the real
// command-line tool, which must work with no key and no database.
import { spawn } from "node:child_process";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import type { AnswerOutcome } from "../../src/lib/answer/answer";
import { pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { buildLock } from "../../src/lib/eval/dataset";
import { cachedEmbedder } from "../../src/lib/eval/embed-cache";
import { CONFIGS } from "../../src/lib/eval/experiments";
import {
  judgeId,
  PROSE_PREFIX_PARSER,
  RUBRIC_V2,
  RUBRIC_V2_SCHEMA,
  type Judge,
} from "../../src/lib/eval/judge";
import {
  appendLabel,
  fileSha256,
  loadRounds,
  roundPaths,
  savePacket,
  sealedItems,
  tasksToLabel,
} from "../../src/lib/eval/label-files";
import {
  decisionsOf,
  draftFile,
  runLabeling,
  writeLabels,
} from "../../src/lib/eval/labeling-session";
import { buildPacket, type HumanLabel, type LabelTask } from "../../src/lib/eval/labels";
import { runEval, type EvalDeps } from "../../src/lib/eval/runner";
import { EvalStore } from "../../src/lib/eval/store";
import {
  judgeCalibration,
  pendingCalibration,
  prepareRound,
  restartRound,
  roundBinding,
  validatedJudge,
  verifyAgreement,
  writeAgreement,
  writeJudgeTransition,
} from "../../src/lib/eval/validation";
import { ingestPages } from "../../src/lib/ingest/ingest";
import type { ChatRequest } from "../../src/lib/llm/chat";
import { outcome, source } from "../helpers/eval-outcomes";
import { factAnswerModel, factItems, oracleLabel, truth } from "../helpers/eval-validation";
import { createFakeChat } from "../helpers/fake-chat";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";
import { scratchRepo } from "../helpers/scratch-repo";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
let pool: pg.Pool;
const repo = scratchRepo();
const root = repo.root;
const items = factItems(20);
const lock = buildLock(items, [], "seed", new Date("2026-10-20T00:00:00Z"), []);
const plan = {
  items,
  fixtures: [],
  lock,
  config: { ...CONFIGS.baseline!, corpus: "test" },
  repetitions: [1],
};

/** Replies under the request's own schema, following the test oracle. */
const schemaJudge = () =>
  createFakeChat(
    (request: ChatRequest) => {
      const all = (tag: string) =>
        [...request.userMessage.matchAll(new RegExp(`<${tag} index="\\d+">([^<]*)`, "g"))].map(
          (m) => m[1]!,
        );
      const texts = [...request.userMessage.matchAll(/<text>([^<]*)<\/text>/g)].map((m) => m[1]!);
      const t = truth(all("key_point"), texts);
      return {
        text: JSON.stringify({
          rubric: "v2-schema",
          key_points: Object.fromEntries(t.present.map((p, i) => [`K${i}`, p])),
          sentences: Object.fromEntries(t.supported.map((s, i) => [`S${i}`, s])),
        }),
      };
    },
    { structuredOutput: true },
  );

beforeAll(async () => {
  pool = new pg.Pool({ connectionString: requireEnv("TEST_DATABASE_URL"), max: 6 });
  const client = await pool.connect();
  try {
    const { rows } = await client.query<{ db: string }>("SELECT current_database() AS db");
    if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
    await client.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
    await runMigrations(client, path.resolve("db/migrations"));
    const report = await ingestPages({
      client,
      corpus: "test",
      baseUrl: FIXTURE_BASE_URL,
      pages: FIXTURE_PAGES.map(fixturePage),
      embedder: createFakeEmbedder("fake-hash-v1").embedder,
      pricing: FREE,
      guard: new SpendGuard(1),
    });
    if (report.stopped) throw new Error(report.stopped);
  } finally {
    client.release();
  }
});

afterAll(async () => {
  await pool?.end();
  repo.remove();
});

/** Plays one person's answers for `tasks` through the real session. These are test answers. */
function answers(tasks: LabelTask[], choose: (t: LabelTask) => HumanLabel) {
  const replies = ["start"];
  for (const t of tasks) {
    const label = choose(t);
    for (const a of [...label.key_points, ...label.sentences]) replies.push(a ? "y" : "n");
  }
  return replies;
}
const session = (round: number, tasks: LabelTask[], replies: (string | null)[]) => {
  const queue = [...replies];
  return runLabeling({
    round,
    tasks,
    draft: draftFile(round, root),
    submit: async (labels) => writeLabels(roundPaths(round, root).labels, labels),
    io: { write: () => {}, ask: async () => queue.shift() ?? null },
  });
};

describe("restarting round 1's annotations", () => {
  it(
    "reuses the stored verdicts, needs fresh labels, and makes no call after the verdicts exist",
    { timeout: 120_000 },
    async () => {
      const answer = factAnswerModel();
      const fake = schemaJudge();
      const judge: Judge = { chat: fake.chat, rubric: RUBRIC_V2_SCHEMA };
      const old: Judge = { chat: fake.chat, rubric: RUBRIC_V2, parser: PROSE_PREFIX_PARSER };
      const store = new EvalStore(pool);
      const deps: EvalDeps = {
        pool,
        store,
        embedder: cachedEmbedder(pool, createFakeEmbedder("fake-hash-v1").embedder),
        embedPricing: FREE,
        chat: answer.chat,
        judge: null,
        priceOf: pricingFor,
        budgetFor: () => new SpendGuard(1),
        retryBackoffMs: () => 0,
      };

      // ---- Answers, the packet, the bound judge, and its verdicts.
      const collected = await runEval(plan, deps);
      const runId = collected.runs[0]!.runId;
      const packet1 = await prepareRound({ root, store, runId, judge: old, items });
      await writeJudgeTransition(1, judge, {
        reason: "test",
        authorization: { on: "2026-10-25", scope: "test" },
        root,
      });
      repo.commit("round 1");
      await runEval(plan, { ...deps, judge });
      const binding = await roundBinding(1, root);
      await judgeCalibration(packet1, {
        pool,
        store,
        judge,
        budgetFor: () => new SpendGuard(1),
        priceOf: pricingFor,
        backoffMs: () => 0,
        binding,
      });
      expect(await pendingCalibration(packet1, store, judgeId(judge))).toEqual([]);

      // ---- Round 1 fails: a "yes" for every decision.
      const allYes = (t: LabelTask): HumanLabel => ({
        task: t.id,
        inputHash: t.inputHash,
        key_points: t.input.keyPoints.map(() => true),
        sentences: t.input.sentences.map(() => true),
        labeledAt: "2026-10-25T00:00:00.000Z",
      });
      for (const t of packet1.tasks) await appendLabel(1, allYes(t), root);
      repo.commit("round 1 labels");
      const failed = await writeAgreement(1, { root, store });
      repo.commit("round 1 agreement");
      expect(failed.report.passes).toBe(false);
      expect(failed.report.keyPoints.humanNo).toBe(0);
      const round1Files = await Promise.all(
        [roundPaths(1, root).packet, roundPaths(1, root).labels, roundPaths(1, root).agreement].map(
          (f) => fileSha256(f),
        ),
      );

      // ---- From here on, no provider may be called.
      const calls = () => ({
        answers: answer.stats.counts + answer.stats.generates,
        judge: fake.stats.counts + fake.stats.generates,
      });
      const before = calls();
      const judgmentsBefore = await pool.query("SELECT count(*)::int AS n FROM eval_judgments");

      const { packet: packet2, reusedVerdicts } = await restartRound({
        root,
        store,
        judge,
        items,
        reason: "Every label was yes.",
        authorizedOn: "2026-11-01",
        exposure: { statement: "aggregate-only", answeredOn: "2026-11-01" },
      });
      repo.commit("round 2 packet");
      expect(reusedVerdicts).toBe(37);
      expect(await pendingCalibration(packet2, store, judgeId(judge))).toEqual([]);
      expect((await sealedItems(items, root)).size).toBe(60);
      await expect(writeAgreement(2, { root, store })).rejects.toThrow(/Labels aren't final/);

      // Fresh labels, interrupted once.
      const round2 = (await loadRounds(root)).at(-1)!;
      const todo = tasksToLabel(round2);
      expect(todo).toHaveLength(37);
      const replies = answers(todo, oracleLabel);
      expect(await session(2, todo, [...replies.slice(0, 40), null])).toBe("paused");
      expect((await loadRounds(root)).at(-1)!.labels).toEqual([]); // a draft isn't a label
      expect(await session(2, todo, [...replies.slice(40), "submit"])).toBe("submitted");
      const labels = (await loadRounds(root)).at(-1)!.labels;
      expect(labels).toHaveLength(37);
      expect(labels.every((l) => l.labeledAt >= packet2.createdAt)).toBe(true);

      await expect(writeAgreement(2, { root, store })).rejects.toThrow(/commit .*labels\.jsonl/);
      repo.commit("round 2 labels");
      const record = await writeAgreement(2, { root, store });
      repo.commit("round 2 agreement");

      expect(calls()).toEqual(before);
      const judgmentsAfter = await pool.query("SELECT count(*)::int AS n FROM eval_judgments");
      expect(judgmentsAfter.rows[0].n).toBe(judgmentsBefore.rows[0].n); // none added or replaced

      expect(record.report.passes).toBe(true);
      expect(record.annotationRestart).toMatchObject({ round: 1 });
      expect((await verifyAgreement(2, root)).problems).toEqual([]);
      expect(await validatedJudge(root)).toMatchObject({
        judgeId: judgeId(judge),
        round: 2,
        reason: null,
      });
      expect((await sealedItems(items, root)).size).toBe(35);

      // Round 1 is exactly what it was.
      expect(
        await Promise.all(
          [
            roundPaths(1, root).packet,
            roundPaths(1, root).labels,
            roundPaths(1, root).agreement,
          ].map((f) => fileSha256(f)),
        ),
      ).toEqual(round1Files);
      expect((await verifyAgreement(1, root)).problems).toEqual([]);
    },
  );
});

describe("the eval:label command", () => {
  const cli = scratchRepo();
  const repoRoot = path.resolve(".");
  afterAll(() => cli.remove());

  /** Runs the real script with no key, no database and no .env, on `input`. */
  const run = (args: string[], input: string) =>
    new Promise<{ code: number | null; out: string }>((resolve) => {
      const loader = pathToFileURL(path.join(repoRoot, "node_modules/tsx/dist/loader.mjs")).href;
      const child = spawn(
        process.execPath,
        ["--import", loader, path.join(repoRoot, "scripts/eval-label.ts"), ...args],
        {
          cwd: cli.root,
          env: {
            PATH: process.env.PATH ?? "",
            SystemRoot: process.env.SystemRoot ?? "",
          } as unknown as NodeJS.ProcessEnv,
          stdio: ["pipe", "pipe", "pipe"],
        },
      );
      let out = "";
      child.stdout.on("data", (c: Buffer) => (out += c.toString()));
      child.stderr.on("data", (c: Buffer) => (out += c.toString()));
      child.on("close", (code) => resolve({ code, out }));
      child.stdin.end(input);
    });

  it(
    "labels, stops, resumes and submits, with no key and no database",
    { timeout: 120_000 },
    async () => {
      const smaller = factItems(20);
      const answered = new Map<string, AnswerOutcome>(
        smaller.map((item, n) => [
          item.id,
          outcome(`- It says ${item.question.replace("?", "")} [S1].`, [
            source("S1", `u${n}`, `Passage ${n}.`),
          ]),
        ]),
      );
      const packet = buildPacket({
        runId: "synthetic",
        judgeId: "synthetic",
        rubric: "v2",
        context: "answer",
        items: smaller,
        outcomes: answered,
        at: new Date("2026-10-25T00:00:00Z"),
      });
      await savePacket(packet, cli.root);
      const total = decisionsOf(packet.tasks).length;

      const first = await run([], ["start", "y", "n", "", "y"].join("\n") + "\n");
      expect(first.code).toBe(0);
      expect(first.out).toContain("How to label");
      expect(first.out).toContain("Stopped. 3 of");
      const status = await run(["status"], "");
      expect(status.code).toBe(0);
      expect(JSON.parse(status.out)).toMatchObject({
        round: 1,
        tasks: 37,
        tasksToLabel: 37,
        submittedLabels: 0,
        decisions: total,
        answered: 3,
      });

      const rest = Array.from({ length: total - 3 }, (_, i) => (i % 2 ? "y" : "n"));
      const second = await run([], [...rest, "submit"].join("\n") + "\n");
      expect(second.code).toBe(0);
      expect(second.out).not.toContain("How to label");
      expect(second.out).toContain("Submitted 37 task(s).");
      expect(first.out + second.out).not.toMatch(/calibration|verdict/i);
      const labels = (await readFile(roundPaths(1, cli.root).labels, "utf8")).trim().split("\n");
      expect(labels).toHaveLength(37);

      const again = await run([], "");
      expect(again.out).toContain("nothing left to label");
      const finished = await run(["status"], "");
      expect(JSON.parse(finished.out)).toMatchObject({
        tasksToLabel: 0,
        submittedLabels: 37,
        ignored: 0, // saved answers aren't unusable once they're submitted
      });
    },
  );
});
