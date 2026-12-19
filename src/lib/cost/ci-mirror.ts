import type { Pool } from "pg";
import {
  mirrorLabel,
  mirrorSettlements,
  PAID_STAGES,
  type GateReceipt,
  type PaidStage,
} from "../eval/gate-run";
import { LedgerBudget, type BudgetStatus } from "./ledger";

// A paid gate run on GitHub spends from its own fresh CI ledger, which forgets everything when the
// job ends. These mirror it in the project's ledger: before the run is authorized, each of its
// repetitions reserves the full per-run cap here, so the overall authorization is held whatever
// the CI database knows; afterwards the run's receipt settles each one at what it counted.
// Without a receipt the reservations stay open at the full cap, and retiring is refused.

/** Reserves `capUsd` for each repetition of one stage at one revision. Never twice. */
export async function reserveMirror(
  pool: Pool,
  budget: string,
  stage: PaidStage,
  headSha: string,
  capUsd: number,
): Promise<BudgetStatus> {
  if (!/^[0-9a-f]{40}$/.test(headSha)) throw new Error("--sha must be a full revision");
  const labels = PAID_STAGES[stage].repetitions.map((r) => mirrorLabel(stage, r, headSha));
  const { rows } = await pool.query<{ n: string }>(
    `SELECT count(*) AS n FROM spend_events WHERE label = ANY($1)`,
    [labels],
  );
  if (Number(rows[0]!.n) > 0)
    throw new Error(`${stage} at ${headSha.slice(0, 12)} was already reserved; nothing changed.`);
  const ledger = new LedgerBudget(pool, budget);
  for (const label of labels) await ledger.reserve(capUsd, label);
  return (await LedgerBudget.status(pool, budget))!;
}

/** Settles one stage's open mirrored reservations from that run's receipt, all or none. */
export async function settleMirror(
  pool: Pool,
  budget: string,
  receipt: GateReceipt,
): Promise<{ settled: { label: string; usd: number }[]; status: BudgetStatus }> {
  const { rows } = await pool.query<{ id: string; label: string; micros: string }>(
    `SELECT id, label, reserved_micros AS micros FROM spend_events
      WHERE budget = $1 AND status = 'reserved' AND label LIKE $2`,
    [budget, `ci ${receipt.stage} r% ${receipt.headSha}`],
  );
  const open = rows.map((r) => ({ id: Number(r.id), label: r.label, micros: Number(r.micros) }));
  const settlements = mirrorSettlements(receipt, open); // throws before anything changes
  const ledger = new LedgerBudget(pool, budget);
  for (const s of settlements) {
    const reservation = open.find((o) => o.id === s.id)!;
    await ledger.settle(reservation, s.usd);
  }
  return {
    settled: settlements.map(({ label, usd }) => ({ label, usd })),
    status: (await LedgerBudget.status(pool, budget))!,
  };
}
