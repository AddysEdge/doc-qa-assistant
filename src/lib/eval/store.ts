import type { Pool } from "pg";
import type { AnswerOutcome } from "../answer/answer";
import type { QuotaTier } from "../cost/quota";
import type { ChatUsageEntry } from "../llm/chat";
import { canonicalJson } from "./dataset";
import { identityHash, type RunIdentity } from "./identity";
import type { JudgeVerdict } from "./metrics";
import type { VerdictParse } from "./judge";

export interface AnswerRecord {
  status: "done" | "error";
  outcome?: AnswerOutcome;
  error?: string;
  /**
   * The Gemini billing tier the answer was produced on (provenance). Records from before this
   * field existed have none; they were all made on the free tier, since billing was never on.
   */
  providerTier?: QuotaTier;
  /** The answer provider (provenance); none on records made before it, which were all Gemini. */
  provider?: string;
}

/**
 * A verdict read offline from a reply that a judge-reply diagnostic captured privately: which
 * capture and report it came from. That call was charged when it was made; recovery reserved and
 * settled nothing.
 */
export interface VerdictRecovery {
  from: "judge-reply-diagnostic";
  report: { file: string; sha256: string };
  capture: { file: string; sha256: string; capturedAt: string };
  recoveredAt: string;
}

export interface JudgmentRecord {
  status: "done" | "error";
  /**
   * sha256 of the exact grading input (judgeInputHash). A judgment counts only for that input,
   * so a verdict can never be attached to a different answer.
   */
  inputHash: string;
  verdict?: JudgeVerdict;
  /** List price of the provider-reported usage, and what the guard counted for the calls. */
  costUsd?: number;
  countedUsd?: number;
  /** Parse attempts (one more after a malformed reply); not the calls sent, see below. */
  attempts?: number;
  /**
   * Call metadata (JudgeCallMetadata), kept from 2026-10-24 on: generation and token-count calls
   * sent, provider-reported usage of each reply, and timings. Absent on earlier records, which
   * read as unknown (judgmentCallMetadata), never as zero.
   */
  generationAttempts?: number;
  tokenCountAttempts?: number;
  usage?: ChatUsageEntry[];
  /** totalMs is absent where it wasn't measured (a verdict recovered from a captured reply). */
  timings?: { countMs: number; generationMs: number; totalMs?: number };
  error?: string;
  /** How the verdict was read (from 2026-10-25). Absent: the strict-1 policy, the only one before. */
  parser?: VerdictParse;
  /** Set when the verdict was recovered offline from a privately captured reply, not judged here. */
  recovery?: VerdictRecovery;
  /** The error record this one replaced, kept whole. */
  supersedes?: JudgmentRecord;
  /** The judge call's billing tier (provenance); none on records made before it. */
  providerTier?: QuotaTier;
  /** The judge's provider (provenance); none on records made before it, which were all Gemini. */
  provider?: string;
}

/** Per-item checkpoints in Postgres, so a run resumes across days, restarts and processes. */
export class EvalStore {
  constructor(private readonly pool: Pool) {}

  /** Registers a run, or confirms an existing one has exactly this identity. Returns its id. */
  async ensureRun(identity: RunIdentity): Promise<string> {
    const id = identityHash(identity);
    await this.pool.query(
      `INSERT INTO eval_runs (id, identity) VALUES ($1, $2) ON CONFLICT (id) DO NOTHING`,
      [id, identity],
    );
    const { rows } = await this.pool.query<{ identity: unknown }>(
      `SELECT identity FROM eval_runs WHERE id = $1`,
      [id],
    );
    if (canonicalJson(rows[0]!.identity) !== canonicalJson(identity)) {
      throw new Error(`Run ${id} exists with a different identity; refusing to mix them`);
    }
    return id;
  }

  async answers(runId: string): Promise<Map<string, AnswerRecord>> {
    const { rows } = await this.pool.query<{
      item_id: string;
      status: "done" | "error";
      result: AnswerRecord;
    }>(`SELECT item_id, status, result FROM eval_answers WHERE run_id = $1`, [runId]);
    return new Map(rows.map((r) => [r.item_id, { ...r.result, status: r.status }]));
  }

  async answer(runId: string, itemId: string): Promise<AnswerRecord | undefined> {
    const { rows } = await this.pool.query<{ status: "done" | "error"; result: AnswerRecord }>(
      `SELECT status, result FROM eval_answers WHERE run_id = $1 AND item_id = $2`,
      [runId, itemId],
    );
    return rows[0] ? { ...rows[0].result, status: rows[0].status } : undefined;
  }

  /** Saves an item's answer. A done answer is never replaced, so repetitions stay independent. */
  async saveAnswer(runId: string, itemId: string, record: AnswerRecord): Promise<void> {
    await this.pool.query(
      `INSERT INTO eval_answers (run_id, item_id, status, result) VALUES ($1, $2, $3, $4)
       ON CONFLICT (run_id, item_id) DO UPDATE
         SET status = EXCLUDED.status, result = EXCLUDED.result, updated_at = now()
         WHERE eval_answers.status = 'error'`,
      [runId, itemId, record.status, record],
    );
  }

  /** A run's judgments by one judge, grouped by item; pick the one for the input you grade. */
  async judgments(runId: string, judgeId: string): Promise<Map<string, JudgmentRecord[]>> {
    const { rows } = await this.pool.query<{
      item_id: string;
      status: "done" | "error";
      input_hash: string;
      result: JudgmentRecord;
    }>(
      `SELECT item_id, status, input_hash, result FROM eval_judgments
        WHERE run_id = $1 AND judge_id = $2`,
      [runId, judgeId],
    );
    const byItem = new Map<string, JudgmentRecord[]>();
    for (const r of rows) {
      const list = byItem.get(r.item_id) ?? [];
      list.push({ ...r.result, status: r.status, inputHash: r.input_hash });
      byItem.set(r.item_id, list);
    }
    return byItem;
  }

  /** The judgment of exactly this grading input, if there is one. */
  async judgmentFor(
    runId: string,
    itemId: string,
    judgeId: string,
    inputHash: string,
  ): Promise<JudgmentRecord | undefined> {
    const { rows } = await this.pool.query<{ status: "done" | "error"; result: JudgmentRecord }>(
      `SELECT status, result FROM eval_judgments
        WHERE run_id = $1 AND item_id = $2 AND judge_id = $3 AND input_hash = $4`,
      [runId, itemId, judgeId, inputHash],
    );
    return rows[0] ? { ...rows[0].result, status: rows[0].status, inputHash } : undefined;
  }

  /** Saves a judgment of one input. A done judgment is never replaced; an errored one is. */
  async saveJudgment(runId: string, itemId: string, judgeId: string, record: JudgmentRecord) {
    if (!record.inputHash) throw new Error("A judgment must name the input it judged");
    await this.pool.query(
      `INSERT INTO eval_judgments (run_id, item_id, judge_id, input_hash, status, result)
       VALUES ($1, $2, $3, $4, $5, $6)
       ON CONFLICT (run_id, item_id, judge_id, input_hash) DO UPDATE
         SET status = EXCLUDED.status, result = EXCLUDED.result, updated_at = now()
         WHERE eval_judgments.status = 'error'`,
      [runId, itemId, judgeId, record.inputHash, record.status, record],
    );
  }

  async runIdentity(runId: string): Promise<RunIdentity | undefined> {
    const { rows } = await this.pool.query<{ identity: RunIdentity }>(
      `SELECT identity FROM eval_runs WHERE id = $1`,
      [runId],
    );
    return rows[0]?.identity;
  }
}
