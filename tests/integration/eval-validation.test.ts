// Judge revalidation end to end (SPEC §5.4), on the test database, with fake answer and judge
// models and synthetic test labels in a scratch git repository: round 1 fails under rubric v1, the
// rubric is revised, Phase A is re-judged from its saved answers, the 10 new tasks need labels,
// and round 2 passes. No real provider is called.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { pricingFor } from "../../src/lib/cost/pricing";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { buildLock } from "../../src/lib/eval/dataset";
import { cachedEmbedder } from "../../src/lib/eval/embed-cache";
import { CONFIGS } from "../../src/lib/eval/experiments";
import { judgeId, RUBRIC_V1, type Judge } from "../../src/lib/eval/judge";
import {
  appendLabel,
  fileSha256,
  loadRounds,
  roundPaths,
  sealedItems,
  tasksToLabel,
} from "../../src/lib/eval/label-files";
import { runEval, type EvalDeps } from "../../src/lib/eval/runner";
import { EvalStore } from "../../src/lib/eval/store";
import {
  judgeCalibration,
  prepareRound,
  reviseRound,
  validatedJudge,
  verifyAgreement,
  writeAgreement,
} from "../../src/lib/eval/validation";
import { ingestPages } from "../../src/lib/ingest/ingest";
import {
  factAnswerModel,
  factItems,
  oracleJudge,
  oracleLabel,
  TEST_RUBRIC_V2,
} from "../helpers/eval-validation";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";
import { scratchRepo } from "../helpers/scratch-repo";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
let pool: pg.Pool;
const repo = scratchRepo();
const root = repo.root;

// 60 answerable dev items, like the real dev split.
const items = factItems(20);
const lock = buildLock(items, [], "seed", new Date("2026-10-20T00:00:00Z"), []);
const plan = {
  items,
  fixtures: [],
  lock,
  config: { ...CONFIGS.baseline!, corpus: "test" },
  repetitions: [1],
};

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

describe("rubric revalidation", () => {
  it(
    "fails v1, revises the rubric, re-judges Phase A, needs the new labels, then passes v2",
    { timeout: 120_000 },
    async () => {
      const answer = factAnswerModel();
      const v1Chat = oracleJudge();
      const v2Chat = oracleJudge();
      const v1: Judge = { chat: v1Chat.chat, rubric: RUBRIC_V1 };
      const v2: Judge = { chat: v2Chat.chat, rubric: TEST_RUBRIC_V2 };
      const store = new EvalStore(pool);
      const deps: EvalDeps = {
        pool,
        store,
        embedder: cachedEmbedder(pool, createFakeEmbedder("fake-hash-v1").embedder),
        embedPricing: FREE,
        chat: answer.chat,
        judge: v1,
        priceOf: pricingFor,
        budgetFor: () => new SpendGuard(1),
        retryBackoffMs: () => 0,
      };
      const calibrationDeps = {
        pool,
        store,
        budgetFor: () => new SpendGuard(1),
        priceOf: pricingFor,
      };

      // ---- Phase A under v1, then round 1.
      const phaseA = await runEval(plan, deps);
      const runId = phaseA.runs[0]!.runId;
      expect(phaseA.runs[0]).toMatchObject({ answered: 60, judged: 60 });
      const sealedBefore = await sealedItems(items, root);
      expect(sealedBefore.size).toBe(60); // every candidate, before any packet

      const packet1 = await prepareRound({ root, store, runId, judge: v1, items });
      repo.commit("round 1 packet");
      for (const t of packet1.tasks) await appendLabel(1, oracleLabel(t), root);
      await expect(writeAgreement(1, { root, store })).rejects.toThrow(/commit .*labels\.jsonl/);
      repo.commit("round 1 labels");
      expect(await judgeCalibration(packet1, { ...calibrationDeps, judge: v1 })).toMatchObject({
        judged: 12,
        stoppedBy: null,
      });
      const record1 = await writeAgreement(1, { root, store });
      repo.commit("round 1 agreement");
      expect(record1.report.passes).toBe(false); // v1 says yes to every borrowed key point
      expect(record1.report.keyPoints.agreement).toBeLessThan(0.85);
      const round1Sha = await fileSha256(roundPaths(1, root).agreement);
      expect((await validatedJudge(root)).judgeId).toBeNull();
      // A failed round releases nothing: its inputs may yet need fresh labels.
      expect((await sealedItems(items, root)).size).toBe(60);

      // ---- The rubric must change before revalidating.
      await expect(reviseRound({ root, store, judge: v1, items })).rejects.toThrow(
        /revise the rubric/,
      );
      const packet2 = await reviseRound({ root, store, judge: v2, items });
      repo.commit("round 2 packet");
      expect(packet2).toMatchObject({ round: 2, runId, rubric: "v9", revises: { round: 1 } });
      const real1 = new Set(packet1.tasks.filter((t) => !t.calibration).map((t) => t.itemId));
      const real2 = packet2.tasks.filter((t) => !t.calibration);
      expect(real2).toHaveLength(35);
      expect(real2.filter((t) => real1.has(t.itemId))).toHaveLength(25);
      expect(packet2.tasks.filter((t) => t.calibration)).toHaveLength(12);

      // ---- Only the 10 new tasks need labels: reused labels are for identical inputs.
      const round2 = (await loadRounds(root))[1]!;
      const fresh = tasksToLabel(round2);
      expect(fresh).toHaveLength(10);
      const used1 = new Set(
        packet1.tasks.flatMap((t) => [t.itemId, t.calibration?.keyPointFrom ?? t.itemId]),
      );
      expect(fresh.filter((t) => used1.has(t.itemId))).toEqual([]);
      await expect(writeAgreement(2, { root, store })).rejects.toThrow(/has no label/);
      for (const t of fresh) await appendLabel(2, oracleLabel(t), root);
      repo.commit("round 2 labels");

      // ---- v1's verdicts don't count for v2: every task still lacks a verdict.
      await expect(writeAgreement(2, { root, store })).rejects.toThrow(
        /47 task\(s\) have no verdict from round 2's judge \(rubric v9\)/,
      );

      // ---- Re-judge Phase A from its saved answers (no new answer), then the calibration tasks.
      const answersBefore = answer.stats.generates;
      const rejudged = await runEval(plan, { ...deps, judge: v2 });
      expect(rejudged.runs[0]).toMatchObject({ runId, answered: 0, judged: 60 });
      expect(answer.stats.generates).toBe(answersBefore);
      await expect(writeAgreement(2, { root, store })).rejects.toThrow(
        /12 task\(s\) have no verdict/,
      );
      expect(await judgeCalibration(packet2, { ...calibrationDeps, judge: v2 })).toMatchObject({
        judged: 12,
      });
      await expect(judgeCalibration(packet2, { ...calibrationDeps, judge: v1 })).rejects.toThrow(
        /another judge or rubric/,
      );

      const record2 = await writeAgreement(2, { root, store });
      repo.commit("round 2 agreement");
      expect(record2.report).toMatchObject({ passes: true, tasks: 47, problems: [] });
      expect(record2.labelFiles.map((f) => f.round)).toEqual([1, 2]);

      // ---- Both reports stay on record, unchanged, and the validated judge is v2's.
      expect(await fileSha256(roundPaths(1, root).agreement)).toBe(round1Sha);
      expect((await verifyAgreement(1, root)).record!.report.passes).toBe(false);
      await expect(writeAgreement(1, { root, store })).rejects.toThrow(/already exists/);
      expect(await validatedJudge(root)).toMatchObject({
        judgeId: judgeId(v2),
        rubric: "v9",
        round: 2,
      });
      expect((await sealedItems(items, root)).size).toBe(25);

      // ---- Evidence changed after the fact no longer validates the judge.
      await appendLabel(1, { ...oracleLabel(packet1.tasks[0]!), labeledAt: "later" }, root);
      repo.commit("an edit to round 1's labels");
      expect((await validatedJudge(root)).reason).toMatch(/round 1's labels changed/);
    },
  );
});
