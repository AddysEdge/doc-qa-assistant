import type { ClientBase, Pool } from "pg";
import { withTransaction } from "../db/transaction";
import type { ChatModel, ChatOperation } from "../llm/chat";
import { NotDispatchedAbortError } from "../llm/errors";
import { wasNotDispatched } from "./spend-guard";

/** Gemini's billing tiers. Free is the default; paid needs GEMINI_TIER=paid and verified limits. */
export type QuotaTier = "free" | "paid";

/**
 * Limits read where the provider shows them for one project and tier, never inferred. A limit is
 * a number, or "unlimited" only where the provider explicitly shows none; an unread limit isn't
 * "unlimited", it leaves the whole group unverified (`limits: null`).
 */
export interface VerifiedLimits {
  /** Requests per Pacific day. */
  perDay: number | "unlimited";
  /** Requests per minute. */
  perMinute: number | "unlimited";
  tier: QuotaTier;
  /** The provider project the limits were read for. */
  project: string;
  checkedOn: string;
  source: string;
}

/**
 * A provider's request quota bucket: each model has its own per tier, counted in Postgres under
 * `name`. `limits` is null until someone has read them where the provider shows them; nothing is
 * sent to an unverified group.
 */
export interface QuotaGroup {
  name: string;
  tier: QuotaTier;
  limits: VerifiedLimits | null;
}

const PROJECT = "the maintainer's AI Studio project"; // its ID is left out of the public copy

// Observed in M3: every generateContent attempt counted toward the daily limit, 503s and timeouts
// included, while countTokens calls didn't (AI Studio showed 5 after run 1's 5 attempts and 3
// count calls). So the tracker counts generate attempts only.
//
// Neither tier's tokens-per-minute limit is enforced here: the tracker counts requests. On the
// free tier AI Studio showed 250K input tokens per minute for both models, which binds only if
// requests average over 50K input tokens at 5 a minute. A rejection for it arrives as a
// retryable 429, and every attempt counts toward the day.
export const QUOTA_GROUPS: Record<QuotaTier, Record<string, QuotaGroup>> = {
  free: {
    "gemini-3.8-flash": {
      name: "gemini-3.8-flash",
      tier: "free",
      limits: {
        perDay: 20,
        perMinute: 5,
        tier: "free",
        project: PROJECT,
        checkedOn: "2026-10-18",
        source: "AI Studio rate-limit page (Free tier)",
      },
    },
    // The judge model.
    "gemini-3.6-flash": {
      name: "gemini-3.6-flash",
      tier: "free",
      limits: {
        perDay: 20,
        perMinute: 5,
        tier: "free",
        project: PROJECT,
        checkedOn: "2026-10-19",
        source: 'AI Studio rate-limit page (Free tier), row "Gemini 3.6 Flash"',
      },
    },
  },
  // Paid-tier limits apply once billing is on, and differ by account. They're read on AI Studio's
  // rate-limit page then, for this project, and recorded here with the date; until then they're
  // unverified and paid mode sends nothing. Free limits are never reused as paid evidence. Paid
  // requests are counted under their own names, so a day's free counts stay as they were.
  paid: {
    "gemini-3.8-flash": { name: "gemini-3.8-flash@paid", tier: "paid", limits: null },
    "gemini-3.6-flash": { name: "gemini-3.6-flash@paid", tier: "paid", limits: null },
  },
};

const PACIFIC = new Intl.DateTimeFormat("en-CA", {
  timeZone: "America/Los_Angeles",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
});

/** The provider's quota day for an instant, as YYYY-MM-DD. Daily quotas reset at midnight Pacific. */
export function pacificDate(at: Date): string {
  return PACIFIC.format(at);
}

/** Thrown before dispatch, so the spend guard settles the attempt at $0 (see wasNotDispatched). */
export class QuotaExhaustedError extends Error {
  readonly dispatched = false;
  readonly retryable = false;
  constructor(
    readonly group: string,
    readonly date: string,
    readonly used: number,
    readonly limit: number,
  ) {
    super(
      `The daily quota for ${group} is used up for ${date} (Pacific): ${used} of ${limit} ` +
        `requests. It resets at midnight Pacific.`,
    );
    this.name = "QuotaExhaustedError";
  }
}

export class QuotaUnverifiedError extends Error {
  readonly dispatched = false;
  readonly retryable = false;
  constructor(
    readonly group: string,
    readonly tier: QuotaTier = "free",
  ) {
    super(
      `The ${tier}-tier limits for ${group} haven't been verified. Read them on AI Studio's ` +
        `rate-limit page for this project and record them in src/lib/cost/quota.ts before ` +
        `calling it.`,
    );
    this.name = "QuotaUnverifiedError";
  }
}

/**
 * The caller cancelled while the request was acquiring quota, so it wasn't sent: it uses no quota
 * and the spend guard settles the attempt at $0.
 */
export class QuotaWaitAbortError extends NotDispatchedAbortError {}

/**
 * One request recorded against a quota group. `release` takes it back off the count, and is only
 * for a request known not to have been sent.
 */
export interface QuotaPermit {
  release(): Promise<void>;
}

/** A wait that ends early, with a rejection, when `signal` aborts. */
function abortableSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new QuotaWaitAbortError(signal));
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new QuotaWaitAbortError(signal!));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export interface QuotaUsage {
  group: string;
  date: string;
  /** Requests this app dispatched that day. */
  recorded: number;
  /** Requests seen on the provider's dashboard but not recorded here. */
  adjusted: number;
  used: number;
  /** The daily limit; "unlimited" when the provider shows none; null when unverified. */
  limit: number | "unlimited" | null;
  tier: QuotaTier;
}

// Requests sent in the last minute are counted against a 60 s window, plus this margin for clock
// differences with the provider.
const MINUTE_MARGIN_MS = 1_000;

async function countUsed(db: ClientBase | Pool, group: string, date: string) {
  const { rows } = await db.query<{ recorded: number; adjusted: number }>(
    `SELECT (SELECT count(*) FROM quota_dispatches
              WHERE quota_group = $1 AND pacific_date = $2)::int AS recorded,
            (SELECT coalesce(sum(requests), 0) FROM quota_adjustments
              WHERE quota_group = $1 AND pacific_date = $2)::int AS adjusted`,
    [group, date],
  );
  const { recorded, adjusted } = rows[0]!;
  return { recorded, adjusted, used: recorded + adjusted };
}

const lockGroup = (client: ClientBase, group: string) =>
  client.query("SELECT pg_advisory_xact_lock(hashtext($1))", [`quota:${group}`]);

/**
 * Counts requests against a quota group in Postgres, so separate processes and restarts share one
 * count. A transaction-scoped advisory lock serializes the check-and-record step per group.
 */
export class QuotaTracker {
  private readonly now: () => Date;
  private readonly sleep: (ms: number, signal?: AbortSignal) => Promise<void>;

  constructor(
    private readonly pool: Pool,
    readonly group: QuotaGroup,
    options: { now?: () => Date; sleep?: (ms: number, signal?: AbortSignal) => Promise<void> } = {},
  ) {
    this.now = options.now ?? (() => new Date());
    this.sleep = options.sleep ?? abortableSleep;
  }

  async usage(date = pacificDate(this.now())): Promise<QuotaUsage> {
    const counts = await countUsed(this.pool, this.group.name, date);
    return {
      group: this.group.name,
      date,
      ...counts,
      limit: this.group.limits?.perDay ?? null,
      tier: this.group.tier,
    };
  }

  /**
   * Records one request before it's sent and returns its permit. Waits while the per-minute limit
   * is full; throws QuotaExhaustedError when the day's limit is reached, and QuotaUnverifiedError
   * when the group's limits are unknown. Call it once per attempt, so retries are counted too.
   * If `signal` aborts before it returns, at any point (a wait, a query, the commit), it throws
   * QuotaWaitAbortError and leaves nothing recorded.
   */
  /** Throws QuotaUnverifiedError, without touching the database, when the limits aren't recorded. */
  assertVerified(): void {
    if (!this.group.limits) throw new QuotaUnverifiedError(this.group.name, this.group.tier);
  }

  async acquire(label: string, signal?: AbortSignal): Promise<QuotaPermit> {
    this.assertVerified();
    const limits = this.group.limits!;
    // Checked after every await inside the transaction, so a cancellation during any query rolls
    // the whole step back.
    const stopIfCancelled = () => {
      if (signal?.aborted) throw new QuotaWaitAbortError(signal);
    };
    for (;;) {
      stopIfCancelled();
      const now = this.now();
      const date = pacificDate(now);
      const step = await withTransaction(this.pool, async (client) => {
        await lockGroup(client, this.group.name);
        stopIfCancelled(); // waiting for the lock can take a while
        const { used } = await countUsed(client, this.group.name, date);
        stopIfCancelled();
        if (limits.perDay !== "unlimited" && used >= limits.perDay) {
          throw new QuotaExhaustedError(this.group.name, date, used, limits.perDay);
        }
        // The perMinute-th most recent request: once it's a minute old, there's room again.
        let oldest: Date | undefined;
        if (limits.perMinute !== "unlimited") {
          const window = await client.query<{ at: Date }>(
            `SELECT dispatched_at AS at FROM quota_dispatches WHERE quota_group = $1
              ORDER BY dispatched_at DESC LIMIT 1 OFFSET $2`,
            [this.group.name, limits.perMinute - 1],
          );
          stopIfCancelled();
          oldest = window.rows[0]?.at;
        }
        const freeAt = oldest ? oldest.getTime() + 60_000 + MINUTE_MARGIN_MS : 0;
        if (freeAt > now.getTime()) return { waitMs: freeAt - now.getTime(), id: null };
        const { rows } = await client.query<{ id: string }>(
          `INSERT INTO quota_dispatches (quota_group, pacific_date, label, dispatched_at)
           VALUES ($1, $2, $3, $4) RETURNING id`,
          [this.group.name, date, label, now],
        );
        stopIfCancelled();
        return { waitMs: 0, id: rows[0]!.id };
      });
      if (step.id === null) {
        await this.sleep(step.waitMs, signal);
        continue;
      }
      const id = step.id;
      const permit: QuotaPermit = { release: () => this.release(id) };
      // A cancellation during COMMIT can't be rolled back, but the request still isn't sent.
      if (signal?.aborted) {
        await permit.release().catch(() => {}); // if it can't be released, it stays counted
        throw new QuotaWaitAbortError(signal);
      }
      return permit;
    }
  }

  /** Takes one recorded request back off the count. Only for a request that wasn't sent. */
  private async release(id: string) {
    await this.pool.query(`DELETE FROM quota_dispatches WHERE id = $1`, [id]);
  }

  /**
   * Brings a day's count up to what the provider's dashboard showed. It never lowers the count:
   * requests recorded here may not have reached the dashboard yet.
   */
  async reconcile(date: string, observedUsed: number, note: string) {
    if (!Number.isSafeInteger(observedUsed) || observedUsed < 0) {
      throw new Error(`Invalid observed usage: ${observedUsed}`);
    }
    return withTransaction(this.pool, async (client) => {
      await lockGroup(client, this.group.name);
      const before = await countUsed(client, this.group.name, date);
      const missing = observedUsed - before.used;
      if (missing > 0) {
        await client.query(
          `INSERT INTO quota_adjustments (quota_group, pacific_date, requests, note)
           VALUES ($1, $2, $3, $4)`,
          [this.group.name, date, missing, note],
        );
      }
      return { before: before.used, after: Math.max(before.used, observedUsed) };
    });
  }
}

/** A model's quota group on a tier; an unknown model is unverified (nothing is sent). */
export function quotaGroupFor(model: string, tier: QuotaTier = "free"): QuotaGroup {
  return (
    QUOTA_GROUPS[tier][model] ?? {
      name: tier === "free" ? model : `${model}@paid`,
      tier,
      limits: null,
    }
  );
}

/**
 * Why a model can't be called on this tier yet, or null when its limits are recorded. Entry
 * points print it before any provider work: the preview and health explain, a run refuses.
 */
export function unverifiedLimits(model: string, tier: QuotaTier): string | null {
  return quotaGroupFor(model, tier).limits
    ? null
    : `${model} has no verified ${tier}-tier limits (GEMINI_TIER=${tier}): read them on AI ` +
        `Studio's rate-limit page for this project and record them in src/lib/cost/quota.ts`;
}

/** Gemini's calls go through its quota on the configured tier; Anthropic's don't. */
export function withProviderQuota(
  chat: ChatModel,
  provider: string,
  pool: Pool,
  tier: QuotaTier = "free",
): ChatModel {
  if (provider !== "gemini") return chat;
  return withQuota(chat, new QuotaTracker(pool, quotaGroupFor(chat.model, tier)));
}

/**
 * The same chat model, but every generate attempt is recorded against its quota first. The
 * request's signal reaches the acquisition, so a cancellation there sends nothing. If the model
 * then reports the request wasn't sent (cancelled before its call), the quota is released; any
 * other outcome may have reached the provider, so it stays counted.
 *
 * With unverified limits nothing reaches this provider at all: `preflight` says so before any
 * other work (callers check it before retrieval or a token count), and a token count is refused
 * too. Token counts aren't counted against the quota: M3 showed they don't use it.
 */
export function withQuota(chat: ChatModel, quota: QuotaTracker): ChatModel {
  const preflight = (operation: ChatOperation) => {
    chat.preflight?.(operation);
    quota.assertVerified();
  };
  return {
    ...chat,
    preflight,
    async countInputTokens(request) {
      preflight("count");
      return chat.countInputTokens(request);
    },
    async generate(request, onPhase) {
      const permit = await quota.acquire(`generate ${chat.model}`, request.signal);
      try {
        return await chat.generate(request, onPhase);
      } catch (err) {
        if (wasNotDispatched(err)) await permit.release().catch(() => {}); // else: stays counted
        throw err;
      }
    },
  };
}
