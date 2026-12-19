import type { ClientBase, Pool } from "pg";
import { withTransaction } from "../db/transaction";
import { LEASE_CLASS } from "../eval/leases";
import {
  BudgetExceededError,
  SpendGuardStoppedError,
  type Budget,
  type Reservation,
} from "./spend-guard";

/** No budget row exists under this name, which means no spending has been approved. */
export class BudgetNotApprovedError extends Error {
  constructor(name: string) {
    super(`No approved budget named "${name}". Create it with: npm run budget -- create`);
    this.name = "BudgetNotApprovedError";
  }
}

export interface BudgetStatus {
  name: string;
  capUsd: number;
  spentUsd: number;
  reservedUsd: number;
  remainingUsd: number;
  openReservations: number;
  settledCalls: number;
  stoppedReason: string | null;
}

/**
 * Today's share of the budget is used up (SPEC §4.9: the deployed demo's daily cap). Raised by
 * reserve, before any call, so it costs nothing. It resets at midnight Pacific.
 */
export class DailyCapReachedError extends BudgetExceededError {
  constructor(message: string) {
    super(message);
    this.name = "DailyCapReachedError";
  }
}

const toMicros = (usd: number) => Math.ceil(usd * 1_000_000);
const toUsd = (micros: number) => micros / 1_000_000;

/**
 * What a budget's calls count today (the Pacific day of `now`), in micro-dollars: settled calls
 * at their cost, open ones at their reservation. The daily cap's rule, shared by reserve (under
 * its row lock) and the health check (read-only).
 */
export async function dailyUsageMicros(
  db: ClientBase | Pool,
  budget: string,
  now: Date,
): Promise<number> {
  const { rows } = await db.query<{ used: string }>(
    `SELECT coalesce(sum(CASE WHEN status = 'settled' THEN actual_micros
                              ELSE reserved_micros END), 0) AS used
       FROM spend_events
      WHERE budget = $1
        AND created_at >= date_trunc('day', $2::timestamptz AT TIME ZONE 'America/Los_Angeles')
                          AT TIME ZONE 'America/Los_Angeles'`,
    [budget, now],
  );
  return Number(rows[0]!.used);
}

/** Whether today's cap leaves room for anything: the health check's view of the daily cap. */
export async function dailyCapStatus(
  db: ClientBase | Pool,
  budget: string,
  dailyCapUsd: number,
  now: Date,
): Promise<{ usedUsd: number; capUsd: number; exhausted: boolean }> {
  const used = await dailyUsageMicros(db, budget, now);
  return { usedUsd: toUsd(used), capUsd: dailyCapUsd, exhausted: used >= toMicros(dailyCapUsd) };
}

/**
 * A spending cap stored in Postgres. Every process using the same name shares it, and a row lock
 * makes concurrent reservations queue up instead of overspending together.
 *
 * With `dailyCapUsd`, a reservation is also refused once the budget's calls today (Pacific day)
 * would pass that amount: settled calls at their cost, open ones at their reservation. The check
 * runs under the same row lock, so concurrent requests can't pass it together.
 */
export class LedgerBudget implements Budget {
  constructor(
    private readonly pool: Pool,
    readonly name: string,
    private readonly options: { dailyCapUsd?: number | null; now?: () => Date } = {},
  ) {}

  static async create(pool: Pool, name: string, capUsd: number): Promise<void> {
    if (!Number.isFinite(capUsd) || capUsd <= 0) throw new Error(`Invalid cap: ${capUsd}`);
    const { rowCount } = await pool.query(
      `INSERT INTO spend_budgets (name, cap_micros) VALUES ($1, $2) ON CONFLICT (name) DO NOTHING`,
      [name, toMicros(capUsd)],
    );
    // Raising an existing cap is a new approval, so it isn't something this method does.
    if (rowCount === 0) throw new Error(`Budget "${name}" already exists; its cap is unchanged`);
  }

  /**
   * Retires an approved row: it can never reserve again, so nothing more can be spent from it.
   * Its cap, its recorded spending and its events stay exactly as they are, and its spending
   * still counts toward whatever authorization it belonged to. It uses the ledger's durable stop,
   * the same one an overrun sets, which every reservation already checks under the row lock.
   * Refused, with nothing changed, while the row has an open reservation, while any eval worker
   * holds a lease, or when the row is already stopped. There is no un-retire: spending again
   * needs a new row, which is a new approval.
   */
  static async retire(
    pool: Pool,
    name: string,
    reason: string,
    now: Date = new Date(),
  ): Promise<BudgetStatus> {
    if (!reason.trim()) throw new Error("Retiring a budget needs a reason.");
    await withTransaction(pool, async (client) => {
      const { rows } = await client.query<{ reserved: string; stopped: string | null }>(
        `SELECT reserved_micros AS reserved, stopped_reason AS stopped
           FROM spend_budgets WHERE name = $1 FOR UPDATE`,
        [name],
      );
      const row = rows[0];
      if (!row) throw new BudgetNotApprovedError(name);
      if (row.stopped)
        throw new Error(`Budget "${name}" is already stopped (${row.stopped}); nothing changed.`);
      const open = await client.query<{ n: string }>(
        `SELECT count(*) AS n FROM spend_events WHERE budget = $1 AND status = 'reserved'`,
        [name],
      );
      if (Number(row.reserved) > 0 || Number(open.rows[0]!.n) > 0)
        throw new Error(`Budget "${name}" has open reservations; nothing changed.`);
      const leases = await client.query<{ n: string }>(
        `SELECT count(*) AS n FROM pg_locks
          WHERE locktype = 'advisory' AND classid = $1 AND granted`,
        [LEASE_CLASS],
      );
      if (Number(leases.rows[0]!.n) > 0)
        throw new Error(
          `An eval worker holds a lease; retire "${name}" once it stops. Nothing changed.`,
        );
      await client.query(`UPDATE spend_budgets SET stopped_reason = $2 WHERE name = $1`, [
        name,
        `retired ${now.toISOString()}: ${reason.trim()}`,
      ]);
    });
    return (await LedgerBudget.status(pool, name))!;
  }

  static async status(pool: Pool, name: string): Promise<BudgetStatus | undefined> {
    const { rows } = await pool.query<{
      cap: string;
      spent: string;
      reserved: string;
      stopped: string | null;
      open: string;
      settled: string;
    }>(
      `SELECT b.cap_micros AS cap, b.spent_micros AS spent, b.reserved_micros AS reserved,
              b.stopped_reason AS stopped,
              count(e.id) FILTER (WHERE e.status = 'reserved') AS open,
              count(e.id) FILTER (WHERE e.status = 'settled') AS settled
         FROM spend_budgets b LEFT JOIN spend_events e ON e.budget = b.name
        WHERE b.name = $1
        GROUP BY b.name`,
      [name],
    );
    const row = rows[0];
    if (!row) return undefined;
    const [cap, spent, reserved] = [row.cap, row.spent, row.reserved].map(Number) as [
      number,
      number,
      number,
    ];
    return {
      name,
      capUsd: toUsd(cap),
      spentUsd: toUsd(spent),
      reservedUsd: toUsd(reserved),
      remainingUsd: toUsd(cap - spent - reserved),
      openReservations: Number(row.open),
      settledCalls: Number(row.settled),
      stoppedReason: row.stopped,
    };
  }

  async reserve(worstCaseUsd: number, label: string): Promise<Reservation> {
    if (!Number.isFinite(worstCaseUsd) || worstCaseUsd < 0) {
      throw new Error(`Invalid reservation for ${label}: ${worstCaseUsd}`);
    }
    const micros = toMicros(worstCaseUsd);
    return withTransaction(this.pool, async (client) => {
      const { rows } = await client.query<{
        cap: string;
        spent: string;
        reserved: string;
        stopped: string | null;
      }>(
        `SELECT cap_micros AS cap, spent_micros AS spent, reserved_micros AS reserved,
                stopped_reason AS stopped
           FROM spend_budgets WHERE name = $1 FOR UPDATE`,
        [this.name],
      );
      const row = rows[0];
      if (!row) throw new BudgetNotApprovedError(this.name);
      if (row.stopped) throw new SpendGuardStoppedError(`Budget "${this.name}": ${row.stopped}`);
      const [cap, spent, reserved] = [row.cap, row.spent, row.reserved].map(Number) as [
        number,
        number,
        number,
      ];
      if (spent + reserved + micros > cap) {
        throw new BudgetExceededError(
          `Budget "${this.name}" exhausted: ${label} needs up to $${toUsd(micros)}, but ` +
            `$${toUsd(spent)} is spent and $${toUsd(reserved)} reserved of $${toUsd(cap)}`,
        );
      }
      const { dailyCapUsd } = this.options;
      if (dailyCapUsd !== undefined && dailyCapUsd !== null) {
        const now = this.options.now?.() ?? new Date();
        const used = await dailyUsageMicros(client, this.name, now);
        if (used + micros > toMicros(dailyCapUsd)) {
          throw new DailyCapReachedError(
            `Budget "${this.name}" reached today's cap: ${label} needs up to $${toUsd(micros)}, ` +
              `and $${toUsd(used)} of the $${dailyCapUsd} daily cap is counted (Pacific day)`,
          );
        }
      }
      const inserted = await client.query<{ id: string }>(
        `INSERT INTO spend_events (budget, label, reserved_micros) VALUES ($1, $2, $3) RETURNING id`,
        [this.name, label, micros],
      );
      await client.query(
        `UPDATE spend_budgets SET reserved_micros = reserved_micros + $2 WHERE name = $1`,
        [this.name, micros],
      );
      return { id: Number(inserted.rows[0]!.id), label, micros };
    });
  }

  /** Same rules as SpendGuard.settle: an overrun or an invalid amount stops the budget. */
  async settle(reservation: Reservation, actualUsd: number): Promise<void> {
    const valid = Number.isFinite(actualUsd) && actualUsd >= 0;
    const actualMicros = valid ? toMicros(actualUsd) : reservation.micros;
    const stoppedReason = !valid
      ? `${reservation.label} reported an invalid cost (${actualUsd})`
      : actualMicros > reservation.micros
        ? `${reservation.label} cost $${toUsd(actualMicros)}, more than its ` +
          `$${toUsd(reservation.micros)} reservation`
        : null;

    await withTransaction(this.pool, async (client) => {
      const updated = await client.query(
        `UPDATE spend_events SET status = 'settled', actual_micros = $2, settled_at = now()
          WHERE id = $1 AND budget = $3 AND status = 'reserved'`,
        [reservation.id, actualMicros, this.name],
      );
      if (updated.rowCount !== 1) {
        throw new Error(`Reservation ${reservation.id} (${reservation.label}) was already settled`);
      }
      await client.query(
        `UPDATE spend_budgets
            SET reserved_micros = reserved_micros - $2,
                spent_micros = spent_micros + $3,
                stopped_reason = COALESCE(stopped_reason, $4)
          WHERE name = $1`,
        [this.name, reservation.micros, actualMicros, stoppedReason],
      );
    });
    if (!valid) throw new SpendGuardStoppedError(stoppedReason!);
  }
}
