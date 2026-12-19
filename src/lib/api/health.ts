import type { Pool } from "pg";
import { ConfigError } from "../config";
import { dailyCapStatus, LedgerBudget } from "../cost/ledger";
import { pacificDate, QuotaTracker, quotaGroupFor, type QuotaTier } from "../cost/quota";

/** What the health check looks at. It never calls a provider, and only reads the database. */
export interface HealthTarget {
  pool: Pool;
  corpus: string;
  embedModel: string;
  dims: number;
  answerProvider: string;
  answerModel: string;
  /** The Gemini tier whose limits apply (GEMINI_TIER; default free). */
  tier?: QuotaTier;
  budgetName: string;
  /** DAILY_CAP_USD, when the deployment sets one. */
  dailyCapUsd?: number | null;
}

export interface HealthReport {
  /** "ok" when the database answers and the corpus is ingested with the configured embeddings. */
  status: "ok" | "unavailable";
  /** Whether a question could be answered now: ok, and the budget and the quota allow it. */
  canAnswer: boolean;
  /** Why canAnswer is false (empty when it's true). */
  reasons: string[];
  checks: {
    database: { ok: boolean; ms?: number; migrations?: number };
    corpus: { ok: boolean; name: string; chunks?: number; embeddings?: string[] };
    budget: {
      ok: boolean;
      name: string;
      remainingUsd?: number;
      stopped?: boolean;
      /** Today's (Pacific) counted spending against DAILY_CAP_USD, when a cap is set. */
      today?: { usedUsd: number; capUsd: number };
    };
    quota: {
      ok: boolean;
      model: string;
      tier?: QuotaTier;
      date?: string;
      used?: number;
      limit?: number | "unlimited" | null;
    };
  };
  /** The build's commit, when the image sets BUILD_SHA. */
  version: string | null;
  at: string;
}

/** The one reason a database failure gives: its message (hosts, settings) stays out of it. */
const DATABASE_FAILED = "the database failed during the health check";

/**
 * Checks the database, the corpus, the answer budget (and today's cap) and today's answer quota,
 * in that order. Each failure is reported, never thrown, so the route always answers.
 */
export async function checkHealth(
  target: HealthTarget,
  { now = new Date(), version = process.env.BUILD_SHA?.trim() || null } = {},
): Promise<HealthReport> {
  const tier = target.tier ?? "free";
  const reasons: string[] = [];
  const checks: HealthReport["checks"] = {
    database: { ok: false },
    corpus: { ok: false, name: target.corpus },
    budget: { ok: false, name: target.budgetName },
    quota: { ok: false, model: target.answerModel },
  };
  const report = (): HealthReport => {
    const status = checks.database.ok && checks.corpus.ok ? "ok" : "unavailable";
    return {
      status,
      canAnswer: status === "ok" && checks.budget.ok && checks.quota.ok,
      reasons,
      checks,
      version,
      at: now.toISOString(),
    };
  };

  try {
    const started = performance.now();
    await target.pool.query("SELECT 1");
    const { rows } = await target.pool.query<{ n: number }>(
      "SELECT count(*)::int AS n FROM schema_migrations",
    );
    checks.database = {
      ok: true,
      ms: Math.round(performance.now() - started),
      migrations: rows[0]!.n,
    };
  } catch {
    reasons.push("the database is unreachable or not migrated");
    return report();
  }

  try {
    await checkCorpus(target, checks, reasons);
    await checkBudget(target, checks, reasons, now);
    await checkQuota(target, tier, checks, reasons, now);
  } catch {
    // The database answered at first and failed later: report it as down, without its message.
    checks.database = { ok: false };
    checks.corpus.ok = false;
    checks.budget.ok = false;
    checks.quota.ok = false;
    reasons.push(DATABASE_FAILED);
  }
  return report();
}

async function checkCorpus(
  target: HealthTarget,
  checks: HealthReport["checks"],
  reasons: string[],
) {
  const { rows } = await target.pool.query<{ chunks: number; embeddings: string[] }>(
    `SELECT count(*)::int AS chunks,
            coalesce(array_agg(DISTINCT embedding_model || '/' || embedding_dims)
                       FILTER (WHERE embedding_model IS NOT NULL), '{}') AS embeddings
       FROM chunks WHERE corpus = $1`,
    [target.corpus],
  );
  const expected = `${target.embedModel}/${target.dims}`;
  const { chunks, embeddings } = rows[0]!;
  checks.corpus = {
    ok: chunks > 0 && embeddings.length === 1 && embeddings[0] === expected,
    name: target.corpus,
    chunks,
    embeddings,
  };
  if (chunks === 0) reasons.push(`corpus "${target.corpus}" isn't ingested`);
  else if (!checks.corpus.ok)
    reasons.push(`corpus "${target.corpus}" isn't embedded with ${expected}`);
}

async function checkBudget(
  target: HealthTarget,
  checks: HealthReport["checks"],
  reasons: string[],
  now: Date,
) {
  const name = target.budgetName;
  const ledger = await LedgerBudget.status(target.pool, name);
  if (!ledger) reasons.push(`no "${name}" budget is approved`);
  else if (ledger.stoppedReason) reasons.push(`the "${name}" budget is stopped`);
  else if (ledger.remainingUsd <= 0) reasons.push(`the "${name}" budget is used up`);
  let ok = !!ledger && !ledger.stoppedReason && ledger.remainingUsd > 0;
  // Today's cap, by the rule reservations use: settled calls at cost, open ones at reservation.
  const today =
    target.dailyCapUsd !== undefined && target.dailyCapUsd !== null
      ? await dailyCapStatus(target.pool, name, target.dailyCapUsd, now)
      : null;
  if (today?.exhausted) {
    if (ok)
      reasons.push(`today's cap on the "${name}" budget is used up; it resets at midnight Pacific`);
    ok = false;
  }
  checks.budget = {
    ok,
    name,
    ...(ledger && { remainingUsd: ledger.remainingUsd, stopped: !!ledger.stoppedReason }),
    ...(today && { today: { usedUsd: today.usedUsd, capUsd: today.capUsd } }),
  };
}

async function checkQuota(
  target: HealthTarget,
  tier: QuotaTier,
  checks: HealthReport["checks"],
  reasons: string[],
  now: Date,
) {
  // Only Gemini runs on a counted quota.
  if (target.answerProvider !== "gemini") {
    checks.quota = { ok: true, model: target.answerModel };
    return;
  }
  const group = quotaGroupFor(target.answerModel, tier);
  const usage = await new QuotaTracker(target.pool, group, { now: () => now }).usage(
    pacificDate(now),
  );
  const exhausted = typeof usage.limit === "number" && usage.used >= usage.limit;
  if (usage.limit === null)
    reasons.push(`${target.answerModel}'s ${tier}-tier limits aren't verified`);
  else if (exhausted) reasons.push(`${target.answerModel}'s daily quota (${tier} tier) is used up`);
  checks.quota = {
    ok: usage.limit !== null && !exhausted,
    model: target.answerModel,
    tier,
    date: usage.date,
    used: usage.used,
    limit: usage.limit,
  };
}

const NO_STORE = { "Cache-Control": "no-store" };

const unavailable = (reason: string) =>
  Response.json(
    { status: "unavailable", canAnswer: false, reasons: [reason], checks: null },
    { status: 503, headers: NO_STORE },
  );

/** GET /api/health: 200 when the service is ready, 503 otherwise, with the report either way. */
export async function handleHealth(
  getTarget: () => HealthTarget,
  options: Parameters<typeof checkHealth>[1] = {},
): Promise<Response> {
  let target: HealthTarget;
  try {
    target = getTarget();
  } catch (err) {
    // A missing setting is reported by name (never its value); anything else stays generic.
    return unavailable(err instanceof ConfigError ? err.message : "the server isn't configured");
  }
  let report: HealthReport;
  try {
    report = await checkHealth(target, options);
  } catch {
    return unavailable("the health check failed");
  }
  return Response.json(report, { status: report.status === "ok" ? 200 : 503, headers: NO_STORE });
}
