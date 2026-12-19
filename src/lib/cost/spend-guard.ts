export class BudgetExceededError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "BudgetExceededError";
  }
}

/** Thrown by reserve() once the guard has stopped, for example after a call cost more than reserved. */
export class SpendGuardStoppedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SpendGuardStoppedError";
  }
}

export interface Reservation {
  readonly id: number;
  readonly label: string;
  readonly micros: number;
}

/**
 * Anything that can hold a spending cap: the in-memory SpendGuard (one run or one request) or
 * the Postgres LedgerBudget (a cap shared across processes and restarts).
 */
export interface Budget {
  reserve(worstCaseUsd: number, label: string): Reservation | Promise<Reservation>;
  settle(reservation: Reservation, actualUsd: number): void | Promise<void>;
}

// Money is tracked in whole micro-dollars (1e-6 USD), rounded up, so repeated additions of tiny
// float amounts can't drift and let a call slip past the cap.
const toMicros = (usd: number) => Math.ceil(usd * 1_000_000);
const toUsd = (micros: number) => micros / 1_000_000;

/**
 * Enforces a spending cap while a run is in progress. Each paid call first reserves its
 * worst-case cost; afterwards the reservation is settled at the real cost.
 */
export class SpendGuard {
  readonly #capMicros: number;
  #spentMicros = 0;
  #reservedMicros = 0;
  #nextId = 1;
  readonly #open = new Set<number>();
  #stoppedReason: string | undefined;

  constructor(readonly capUsd: number) {
    if (!(capUsd >= 0)) throw new Error(`Invalid budget cap: ${capUsd}`);
    this.#capMicros = toMicros(capUsd);
  }

  get spentUsd(): number {
    return toUsd(this.#spentMicros);
  }

  get reservedUsd(): number {
    return toUsd(this.#reservedMicros);
  }

  /** Why the guard refuses all further calls, if it has stopped. */
  get stoppedReason(): string | undefined {
    return this.#stoppedReason;
  }

  /**
   * Throws BudgetExceededError, without reserving, when the worst case doesn't fit. Throws
   * SpendGuardStoppedError once the guard has stopped.
   */
  reserve(worstCaseUsd: number, label: string): Reservation {
    if (this.#stoppedReason !== undefined) throw new SpendGuardStoppedError(this.#stoppedReason);
    if (!Number.isFinite(worstCaseUsd) || worstCaseUsd < 0) {
      throw new Error(`Invalid reservation for ${label}: ${worstCaseUsd}`);
    }
    const micros = toMicros(worstCaseUsd);
    if (this.#spentMicros + this.#reservedMicros + micros > this.#capMicros) {
      throw new BudgetExceededError(
        `Budget exhausted: ${label} needs up to $${toUsd(micros)}, but $${this.spentUsd} is spent ` +
          `and $${this.reservedUsd} reserved of the $${this.capUsd} cap`,
      );
    }
    this.#reservedMicros += micros;
    const reservation = { id: this.#nextId++, label, micros };
    this.#open.add(reservation.id);
    return reservation;
  }

  /**
   * Replaces a reservation with what the call really cost. A cost above the reservation is
   * recorded, then stops the guard: the worst-case estimate was wrong, so later ones can't be
   * trusted either.
   */
  settle(reservation: Reservation, actualUsd: number): void {
    if (!this.#open.delete(reservation.id)) {
      throw new Error(`Reservation ${reservation.id} (${reservation.label}) was already settled`);
    }
    this.#reservedMicros -= reservation.micros;
    if (!Number.isFinite(actualUsd) || actualUsd < 0) {
      // We can't know what was billed, so count the worst case and stop.
      this.#spentMicros += reservation.micros;
      this.#stoppedReason = `${reservation.label} reported an invalid cost (${actualUsd})`;
      throw new SpendGuardStoppedError(this.#stoppedReason);
    }
    const actualMicros = toMicros(actualUsd);
    this.#spentMicros += actualMicros;
    if (actualMicros > reservation.micros) {
      this.#stoppedReason =
        `${reservation.label} cost $${toUsd(actualMicros)}, more than its ` +
        `$${toUsd(reservation.micros)} reservation`;
    }
  }
}

export interface BudgetedCall {
  label: string;
  /**
   * What one attempt reserves: input tokens plus max output tokens. It's a guaranteed bound
   * only where the provider documents one (Voyage). For Anthropic input it's an estimate with
   * a margin; an overrun then stops the budget rather than being prevented.
   */
  worstCaseUsd: number;
  maxRetries?: number;
  isRetryable?: (err: unknown) => boolean;
  backoffMs?: (retry: number) => number;
  /** Must end early (reject) when `signal` aborts. */
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
  /** Once aborted, no new attempt is reserved or dispatched, and no retry happens. */
  signal?: AbortSignal;
  /**
   * Runs before each attempt, retries included, before anything is reserved. If it throws, the
   * call ends there with nothing reserved or sent (a closed dispatch gate, an unverified quota).
   */
  beforeAttempt?: () => void;
}

const defaultIsRetryable = (err: unknown) =>
  typeof err === "object" && err !== null && (err as { retryable?: unknown }).retryable === true;

/**
 * An error raised before the request left this process, such as a quota check refusing it. Its
 * attempt settles at $0 instead of the full reservation, because nothing could have been billed.
 */
export const wasNotDispatched = (err: unknown) =>
  typeof err === "object" && err !== null && (err as { dispatched?: unknown }).dispatched === false;

/** A backoff wait that ends as soon as the call is cancelled. */
function abortableSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason);
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(signal.reason);
      },
      { once: true },
    );
  });
}

/**
 * Runs a paid call under the guard. Every attempt, including each retry, reserves its worst case
 * first. A failed attempt is counted at its full reservation, because the provider may have
 * billed it; that includes an attempt that was dispatched and then cancelled. The exception is
 * an error marked `dispatched: false` (see wasNotDispatched), which settles at $0. After
 * cancellation no new attempt starts.
 */
export async function callWithBudget<T>(
  budget: Budget,
  call: BudgetedCall,
  attempt: () => Promise<{ value: T; actualUsd: number }>,
): Promise<T> {
  const {
    maxRetries = 2,
    isRetryable = defaultIsRetryable,
    backoffMs = (retry) => 1000 * 2 ** retry,
    sleep = abortableSleep,
    signal,
  } = call;

  for (let retry = 0; ; retry++) {
    signal?.throwIfAborted(); // before reserving: a cancelled call costs nothing
    call.beforeAttempt?.();
    const label = retry === 0 ? call.label : `${call.label} (retry ${retry})`;
    const reservation = await budget.reserve(call.worstCaseUsd, label);
    let outcome: { value: T; actualUsd: number };
    try {
      signal?.throwIfAborted(); // cancelled while reserving: release, don't dispatch
    } catch (err) {
      await budget.settle(reservation, 0);
      throw err;
    }
    try {
      outcome = await attempt();
    } catch (err) {
      await budget.settle(reservation, wasNotDispatched(err) ? 0 : toUsd(reservation.micros));
      if (signal?.aborted) throw signal.reason;
      if (retry >= maxRetries || !isRetryable(err)) throw err;
      await sleep(backoffMs(retry), signal);
      continue;
    }
    await budget.settle(reservation, outcome.actualUsd);
    return outcome.value;
  }
}

export interface MeteredCall {
  label: string;
  reservedUsd: number;
  /** What the budget counted when the call settled; null while it's still open. */
  countedUsd: number | null;
}

/**
 * Wraps a budget to record what one request reserved and was counted for, call by call. Amounts
 * use the guard's micro-dollar rounding, so the total equals what the guard counted.
 */
export function meterBudget(budget: Budget) {
  const calls: MeteredCall[] = [];
  const byReservation = new Map<Reservation, MeteredCall>();
  const metered: Budget = {
    async reserve(worstCaseUsd, label) {
      const reservation = await budget.reserve(worstCaseUsd, label);
      const call: MeteredCall = { label, reservedUsd: toUsd(reservation.micros), countedUsd: null };
      calls.push(call);
      byReservation.set(reservation, call);
      return reservation;
    },
    async settle(reservation, actualUsd) {
      const call = byReservation.get(reservation);
      if (call) {
        // An invalid amount is counted at the full reservation, as SpendGuard does.
        const valid = Number.isFinite(actualUsd) && actualUsd >= 0;
        call.countedUsd = valid ? toUsd(toMicros(actualUsd)) : call.reservedUsd;
      }
      await budget.settle(reservation, actualUsd);
    },
  };
  return {
    budget: metered,
    calls,
    /** Everything counted so far; an unsettled call counts at its reservation. */
    countedUsd: () =>
      toUsd(calls.reduce((sum, c) => sum + toMicros(c.countedUsd ?? c.reservedUsd), 0)),
  };
}

/**
 * Settles every part even if one throws, synchronously or not, then reports the first failure.
 * The async wrapper turns a synchronous throw into a rejected promise instead of skipping the rest.
 */
async function settleAll(budgets: Budget[], parts: Reservation[], actualUsd: number) {
  const results = await Promise.allSettled(
    parts.map((part, i) => (async () => budgets[i]!.settle(part, actualUsd))()),
  );
  const failed = results.find((r) => r.status === "rejected");
  if (failed) throw failed.reason;
}

interface StackedReservation extends Reservation {
  readonly parts: Reservation[];
}

/**
 * Several caps at once, e.g. a per-request cap on top of the approved total. A reservation must
 * fit every one of them, so a per-request cap can never quietly replace the total.
 */
export function stackBudgets(budgets: Budget[]): Budget {
  return {
    async reserve(worstCaseUsd, label) {
      const parts: Reservation[] = [];
      try {
        for (const budget of budgets) parts.push(await budget.reserve(worstCaseUsd, label));
      } catch (err) {
        // Release what was already reserved: no call is made.
        await settleAll(budgets, parts, 0);
        throw err;
      }
      const reservation: StackedReservation = {
        id: 0,
        label,
        micros: toMicros(worstCaseUsd),
        parts,
      };
      return reservation;
    },
    async settle(reservation, actualUsd) {
      await settleAll(budgets, (reservation as StackedReservation).parts, actualUsd);
    },
  };
}
