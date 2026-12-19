// Paid quality-gate runs on GitHub (SPEC §6, M5-CONTROL). Paid execution is off unless
// one exact run is authorized: QUALITY_GATE_ENABLED is "true" and GATE_PAID_RUN names the stage
// and the full head revision, on its first attempt. Each repetition has its own spending cap and
// call ceiling in the run's fresh CI ledger, and the run leaves a receipt. The project's own
// ledger reserves each repetition's full cap before the run is authorized and settles it from the
// receipt afterwards, so a fresh CI database never resets the overall authorization.

/** The authorized M5 stages. Repetition numbers no committed run of that pipeline has used. */
export const PAID_STAGES = {
  "hosted-baseline": {
    event: "workflow_dispatch",
    repetitions: [5, 6, 7],
    role: "clean",
  },
  "control-pr": { event: "pull_request", repetitions: [2], role: "control" },
  "clean-pr": { event: "pull_request", repetitions: [8], role: "clean" },
} as const;
export type PaidStage = keyof typeof PAID_STAGES;
export const isPaidStage = (s: string): s is PaidStage => Object.hasOwn(PAID_STAGES, s);

/** Generation calls (answers, verdicts and retries) per repetition; token counts too. */
export const REPETITION_CEILING = 65;
/** One judged smoke run's expected list price (M4-PLAN: about $0.309), rounded up. */
export const EXPECTED_REPETITION_USD = 0.31;
/** Available credit must be at least this multiple of the next repetition's expected cost. */
export const CREDIT_MARGIN = 1.5;

export interface RunContext {
  /** vars.QUALITY_GATE_ENABLED */
  enabled: string | undefined;
  /** vars.GATE_PAID_RUN: "<stage>:<full head revision>" */
  authorization: string | undefined;
  eventName: string;
  runAttempt: string;
  sameRepository: boolean;
  /** The pull request's head revision, or the dispatched revision. */
  headSha: string;
  /** workflow_dispatch's mode input. */
  mode?: string;
}

export type RunDecision =
  | {
      paid: true;
      stage: PaidStage;
      repetitions: readonly number[];
      role: "clean" | "control";
    }
  | { paid: false; reason: string };

const no = (reason: string): RunDecision => ({ paid: false, reason });

/** Whether this exact workflow run may make paid calls. Anything unexpected means no. */
export function paidRunDecision(c: RunContext): RunDecision {
  if (c.enabled !== "true") return no("QUALITY_GATE_ENABLED isn't true");
  if (!c.sameRepository) return no("a fork pull request has no secrets");
  if (c.runAttempt !== "1") return no("a re-run never makes paid calls again");
  const match = /^([a-z-]+):([0-9a-f]{40})$/.exec(c.authorization ?? "");
  if (!match) return no("no paid run is authorized");
  const [, stage, sha] = match as unknown as [string, string, string];
  if (!isPaidStage(stage)) return no(`"${stage}" isn't an authorized stage`);
  const spec = PAID_STAGES[stage];
  if (spec.event !== c.eventName) return no(`${stage} doesn't run on ${c.eventName}`);
  if (c.eventName === "workflow_dispatch" && c.mode !== stage)
    return no(`the dispatch asked for ${c.mode ?? "nothing"}, not ${stage}`);
  if (sha !== c.headSha) return no("the authorization names another revision");
  return { paid: true, stage, repetitions: spec.repetitions, role: spec.role };
}

/**
 * Null when the credit left covers the next repetition with the margin: the reading the maintainer gave,
 * minus what this run has already counted. Never tested by making a call.
 */
export function creditProblem(
  availableUsd: number,
  countedSoFarUsd: number,
  nextUsd = EXPECTED_REPETITION_USD,
): string | null {
  if (!Number.isFinite(availableUsd) || availableUsd <= 0)
    return "no valid available-credit figure was given";
  const left = availableUsd - countedSoFarUsd;
  const need = CREDIT_MARGIN * nextUsd;
  return left + 1e-9 >= need
    ? null
    : `credit left $${left.toFixed(6)} is below ${CREDIT_MARGIN} × $${nextUsd} = $${need.toFixed(6)}`;
}

/** A CI budget row's name: one per repetition, so each has its own cap. */
export const repetitionBudget = (stage: PaidStage, repetition: number) =>
  `ci-${stage}-r${repetition}`;

export interface BudgetRow {
  name: string;
  capMicros: number;
  spentMicros: number;
  reservedMicros: number;
  stoppedReason: string | null;
}
/** Ledger events grouped by the label's first word (answer, judge, count, embed). */
export interface EventGroup {
  budget: string;
  kind: string;
  events: number;
  open: number;
}

export interface ReceiptEntry {
  budget: string;
  capUsd: number;
  spentUsd: number;
  openReservedUsd: number;
  /** Spent plus anything still reserved: an unsettled call counts at its worst case. */
  countedUsd: number;
  generationCalls: number;
  tokenCounts: number;
  embeddings: number;
  openEvents: number;
  stoppedReason: string | null;
}

const usd = (micros: number) => micros / 1_000_000;

export function receiptEntries(budgets: BudgetRow[], groups: EventGroup[]): ReceiptEntry[] {
  return budgets.map((b) => {
    const mine = groups.filter((g) => g.budget === b.name);
    const of = (...kinds: string[]) =>
      mine.filter((g) => kinds.includes(g.kind)).reduce((n, g) => n + g.events, 0);
    return {
      budget: b.name,
      capUsd: usd(b.capMicros),
      spentUsd: usd(b.spentMicros),
      openReservedUsd: usd(b.reservedMicros),
      countedUsd: usd(b.spentMicros + b.reservedMicros),
      generationCalls: of("answer", "judge"),
      tokenCounts: of("count"),
      embeddings: of("embed"),
      openEvents: mine.reduce((n, g) => n + g.open, 0),
      stoppedReason: b.stoppedReason,
    };
  });
}

export interface GateReceipt {
  schema: 1;
  kind: "gate-receipt";
  stage: PaidStage;
  headSha: string;
  runId: string;
  runAttempt: string;
  protocol: string | null;
  /** Every CI budget row this run created; a repetition without one never started. */
  entries: ReceiptEntry[];
  totals: { countedUsd: number; generationCalls: number; tokenCounts: number };
}

/** The project ledger's label for one mirrored repetition. */
export const mirrorLabel = (stage: PaidStage, repetition: number, headSha: string) =>
  `ci ${stage} r${repetition} ${headSha}`;

export interface OpenMirror {
  id: number;
  label: string;
  micros: number;
}

/**
 * What each open mirrored reservation of one stage and revision settles at, from that run's
 * receipt: the repetition's counted amount, or 0 when the receipt shows its budget row was never
 * created (so nothing could be called). Throws, settling nothing, when the receipt doesn't match.
 */
export function mirrorSettlements(
  receipt: GateReceipt,
  open: OpenMirror[],
): { id: number; label: string; usd: number }[] {
  if (receipt.schema !== 1 || receipt.kind !== "gate-receipt") throw new Error("not a receipt");
  if (receipt.runAttempt !== "1") throw new Error("the receipt is from a re-run");
  const stage = receipt.stage;
  if (!isPaidStage(stage)) throw new Error(`the receipt's stage "${String(stage)}" is unknown`);
  const known = new Set<string>(
    PAID_STAGES[stage].repetitions.map((r) => repetitionBudget(stage, r)),
  );
  const unexpected = receipt.entries.filter(
    (e) => !known.has(e.budget) && e.budget !== `ci-${stage}-assemble`,
  );
  if (unexpected.length)
    throw new Error(`unexpected CI budgets: ${unexpected.map((e) => e.budget)}`);
  const assemble = receipt.entries.find((e) => e.budget === `ci-${stage}-assemble`);
  if (assemble && assemble.countedUsd > 0)
    throw new Error("the assembly counted spending, which it can't: accounting is uncertain");
  const settlements = PAID_STAGES[stage].repetitions.map((repetition) => {
    const label = mirrorLabel(stage, repetition, receipt.headSha);
    const reservation = open.find((o) => o.label === label);
    if (!reservation) throw new Error(`no open reservation "${label}"`);
    const entry = receipt.entries.find((e) => e.budget === repetitionBudget(stage, repetition));
    return { id: reservation.id, label, usd: entry ? entry.countedUsd : 0 };
  });
  const total = settlements.reduce((n, s) => n + s.usd, 0);
  if (Math.abs(total - receipt.totals.countedUsd) > 1e-6)
    throw new Error("the receipt's total doesn't match its repetitions");
  return settlements;
}
