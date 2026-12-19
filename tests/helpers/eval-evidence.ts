import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import type { AnswerOutcome } from "../../src/lib/answer/answer";
import type { DatasetLock } from "../../src/lib/eval/dataset";
import { configFor } from "../../src/lib/eval/experiments";
import { identityHash } from "../../src/lib/eval/identity";
import { judgeId, judgeIdentity, type Judge } from "../../src/lib/eval/judge";
import { appendLabel, savePacket } from "../../src/lib/eval/label-files";
import { buildPacket } from "../../src/lib/eval/labels";
import { aggregate } from "../../src/lib/eval/metrics";
import {
  RESULTS_DIR,
  type EvalResultFile,
  type ExecutionIdentity,
} from "../../src/lib/eval/selection";
import type { EvalStore } from "../../src/lib/eval/store";
import { writeAgreement } from "../../src/lib/eval/validation";
import { outcome, source } from "./eval-outcomes";
import { factItems, oracleLabel, truthOf } from "./eval-validation";
import type { scratchRepo } from "./scratch-repo";

type Repo = ReturnType<typeof scratchRepo>;

/**
 * A committed validation round for `judge` in `repo`. With `passes`, the judge's verdicts are the
 * oracle's (as the synthetic labels are); otherwise it says yes to everything and fails.
 */
export async function validationRound(repo: Repo, judge: Judge, passes = true) {
  const items = factItems(20);
  const outcomes = new Map<string, AnswerOutcome>(
    items.map((item, n) => [
      item.id,
      outcome(`It says ${item.question.replace("?", "")} [S1].`, [
        source("S1", `u${n}`, `Passage ${n}.`),
        source("S2", `v${n}`, `Other ${n}.`),
      ]),
    ]),
  );
  const packet = buildPacket({
    runId: "phase-a",
    judgeId: judgeId(judge),
    rubric: judge.rubric.version,
    items,
    outcomes,
    at: new Date("2026-10-20T00:00:00Z"),
  });
  await savePacket(packet, repo.root);
  for (const t of packet.tasks) await appendLabel(1, oracleLabel(t), repo.root);
  repo.commit("round 1 packet and labels");
  // Stored verdicts, as the judge made them in Phase A and for the calibration tasks.
  const store = {
    async judgmentFor(_run: string, _item: string, _judge: string, inputHash: string) {
      const task = packet.tasks.find((t) => t.inputHash === inputHash)!;
      const truth = truthOf(task.input);
      return {
        status: "done",
        inputHash,
        verdict: {
          rubric: judge.rubric.version,
          key_points: truth.present.map((p, index) => ({ index, present: !passes || p })),
          sentences: truth.supported.map((s, index) => ({ index, supported: !passes || s })),
        },
      };
    },
  } as unknown as EvalStore;
  const record = await writeAgreement(1, { root: repo.root, store });
  repo.commit("round 1 agreement");
  return record;
}

let stamp = 0;

/** Writes a results file under eval/results, named so that later calls sort later. */
export async function writeEvidence(root: string, name: string, result: unknown) {
  const dir = path.join(root, RESULTS_DIR);
  await mkdir(dir, { recursive: true });
  const file = `${RESULTS_DIR}/${String(stamp++).padStart(6, "0")}-${name}.json`;
  await writeFile(path.join(root, file), JSON.stringify(result, null, 2) + "\n");
  return file;
}

/**
 * A complete, judged smoke results file for `config`, one run per repetition, each run's
 * identity being `base` with the config's own settings (and its own corpus for chunk-400).
 */
export function smokeResults(opts: {
  config: string;
  base: ExecutionIdentity;
  lock: DatasetLock;
  judge: Judge;
  correctness: number[];
  repetitions?: number[];
}): EvalResultFile {
  const config = configFor(opts.config);
  const corpus =
    config.corpus === opts.base.config.corpus
      ? opts.base.corpus
      : { ...opts.base.corpus, name: config.corpus, digest: `${config.corpus}-digest` };
  const repetitions = opts.repetitions ?? opts.correctness.map((_, i) => i + 1);
  return {
    schema: 2,
    kind: "eval",
    status: "complete",
    subset: "smoke",
    includesTest: false,
    config,
    dataset: opts.lock.datasetHash,
    judge: judgeIdentity(opts.judge),
    judgeId: judgeId(opts.judge),
    runs: repetitions.map((repetition, i) => {
      const identity = { ...opts.base, config, corpus, repetition };
      return {
        runId: identityHash(identity),
        repetition,
        identity,
        aggregates: {
          ...aggregate([]),
          items: opts.lock.smoke.length,
          correctness: opts.correctness[i]!,
          citationSupport: 0.9,
          forgedIdRate: 0,
          validationFailureRate: 0,
        },
        items: opts.lock.smoke.map((id) => ({ id })),
      };
    }),
  };
}
