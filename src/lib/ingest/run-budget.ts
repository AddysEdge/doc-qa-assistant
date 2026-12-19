import type { Pool } from "pg";
import { BudgetNotApprovedError, LedgerBudget, type BudgetStatus } from "../cost/ledger";
import { SpendGuard, stackBudgets, type Budget } from "../cost/spend-guard";

/**
 * What a real ingestion run spends from: the run's own cap (`--max-usd`) stacked on the approved
 * ledger row (`--budget`). Every embedding batch must fit both, and each one is recorded against
 * the row, so the allocation it was approved under counts it across runs and restarts. With the
 * per-run guard alone, a run's spending would be visible in its result file only.
 *
 * Refuses before any call when the row doesn't exist or has stopped.
 */
export async function ingestionBudget(
  pool: Pool,
  name: string,
  maxUsd: number,
): Promise<{ budget: Budget; guard: SpendGuard; before: BudgetStatus }> {
  const before = await LedgerBudget.status(pool, name);
  if (!before) throw new BudgetNotApprovedError(name);
  if (before.stoppedReason) {
    throw new Error(`Budget "${name}" is stopped: ${before.stoppedReason}`);
  }
  const guard = new SpendGuard(maxUsd);
  return { budget: stackBudgets([guard, new LedgerBudget(pool, name)]), guard, before };
}
