import type { AnswerOutcome } from "../answer/answer";
import { countAnswerAttempts } from "../api/events";
import { judgmentCallMetadata } from "./judge";
import { percentile } from "./metrics";
import type { EvalStore, JudgmentRecord } from "./store";

const usd = (value: number) => Math.round(value * 1e7) / 1e7;
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);
const latency = (ms: number[]) => ({
  n: ms.length,
  p50Ms: percentile(ms, 50),
  p95Ms: percentile(ms, 95),
});

/** The verdicts' calls, tokens, timings and costs, in aggregate. */
function verdictSummary(judgments: JudgmentRecord[]) {
  const verdicts = judgments.map((j) => ({ status: j.status, ...judgmentCallMetadata(j) }));
  const known = verdicts.filter((v) => v.known);
  return {
    done: verdicts.filter((v) => v.status === "done").length,
    errors: verdicts.filter((v) => v.status === "error").length,
    withMetadata: known.length,
    withoutMetadata: verdicts.length - known.length,
    // Of the verdicts with metadata: calls sent, provider-reported tokens and times.
    generationAttempts: sum(known.map((v) => v.generationAttempts!)),
    tokenCountAttempts: sum(known.map((v) => v.tokenCountAttempts!)),
    parseAttempts: sum(known.map((v) => v.parseAttempts ?? 0)),
    inputTokens: sum(known.flatMap((v) => v.usage!.map((u) => u.inputTokens))),
    outputTokens: sum(known.flatMap((v) => v.usage!.map((u) => u.outputTokens))),
    // A recovered verdict's total time wasn't measured: it's left out, never counted as 0.
    latency: latency(known.flatMap((v) => v.timings?.totalMs ?? [])),
    // Every verdict record keeps its costs, including the earlier ones.
    listPriceUsd: usd(sum(verdicts.map((v) => v.costUsd ?? 0))),
    guardCountedUsd: usd(sum(verdicts.map((v) => v.countedUsd ?? 0))),
  };
}

/**
 * What a run's answers and verdicts used, cost and took, in aggregate: outcomes, calls, tokens,
 * timings, list prices of the provider-reported usage, and what the guard counted. Aggregates
 * only, so nothing per item leaves the store and per-item verdicts stay sealed. Verdicts saved
 * before their call metadata was kept are counted apart as unknown; their tokens and timings are
 * never estimated. Timings are observations of this run, not a benchmark.
 *
 * The run's own items' verdicts and its calibration verdicts (stored under the same run by
 * eval:label) are summarized apart, so neither one's costs hide in the other's; the calibration
 * summary is counts and sums only, and names no task or item.
 */
export async function runCallSummary(store: EvalStore, runId: string, judgeKey: string | null) {
  const answers = [...(await store.answers(runId)).values()];
  const done = answers.filter((a) => a.status === "done").map((a) => a.outcome as AnswerOutcome);
  const byItem = judgeKey ? [...(await store.judgments(runId, judgeKey)).entries()] : [];
  const isCalibration = (item: string) => item.startsWith("calibration:");
  const own = byItem.filter(([item]) => !isCalibration(item)).flatMap(([, list]) => list);
  const calibration = byItem.filter(([item]) => isCalibration(item)).flatMap(([, list]) => list);
  return {
    answers: {
      done: done.length,
      answered: done.filter((o) => o.kind === "answer").length,
      refused: done.filter((o) => o.kind === "refusal").length,
      errors: answers.length - done.length,
      // Of the done answers: attempts reserved (retries included), tokens, times and costs.
      generationAttempts: sum(done.map((o) => countAnswerAttempts(o.spend.calls))),
      inputTokens: sum(done.flatMap((o) => o.usage.chat.map((u) => u.inputTokens))),
      outputTokens: sum(done.flatMap((o) => o.usage.chat.map((u) => u.outputTokens))),
      latency: latency(done.map((o) => o.timings.totalMs)),
      listPriceUsd: usd(sum(done.map((o) => o.costUsd.answer))),
      queryEmbeddingListPriceUsd: usd(sum(done.map((o) => o.costUsd.queryEmbedding))),
      guardCountedUsd: usd(sum(done.map((o) => o.spend.countedUsd))),
    },
    verdicts: verdictSummary(own),
    calibrationVerdicts: verdictSummary(calibration),
  };
}
