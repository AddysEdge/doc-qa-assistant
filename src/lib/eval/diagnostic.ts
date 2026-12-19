import { AnswerError, answerFromSources, type AnswerOutcome } from "../answer/answer";
import type { Source } from "../answer/prompt";
import {
  MARKDOWN_PROTOCOL,
  sentencePolicyFor,
  UNITS_PROTOCOL,
  UNITS2_PROTOCOL,
  UNITS3_PROTOCOL,
  CONTROL1_PROTOCOL,
  type AnswerProtocol,
} from "../answer/protocol";
import { countAnswerAttempts } from "../api/events";
import { checkCitations, type CitationCheck } from "../citations/validate";
import { DispatchGate, DispatchRefusedError, type DispatchLimits } from "../cost/dispatch-gate";
import type { ModelPricing } from "../cost/pricing";
import { BudgetExceededError, SpendGuardStoppedError, type Budget } from "../cost/spend-guard";
import type { ChatModel } from "../llm/chat";
import { ProviderError, ProviderTimeoutError } from "../llm/errors";
import { canonicalJson, sha256, type EvalItem, type ItemType } from "./dataset";
import { promptIdentity, protocolIdentity, type RunIdentity } from "./identity";

// An answer diagnostic re-asks a fixed cohort of questions with one change, another answer model
// or another answer protocol (never both), giving it each question's stored passages exactly
// (same text, order and ids), so that change is the only difference. It calls no retrieval,
// embedding or judge, saves nothing to the eval tables, and its report can't stand in for an
// eval: selection rejects it (wrong schema and kind).

/** The cohort: every frozen dev item of one type, in dataset order. Never a hand-picked subset. */
export const diagnosticCohort = (items: EvalItem[], type: ItemType): EvalItem[] =>
  items.filter((i) => i.split === "dev" && i.type === type);

/** Settings that differ between two answer models' identities, apart from the model itself. */
export function settingsDifferences(
  a: Record<string, unknown>,
  b: Record<string, unknown>,
): string[] {
  return [...new Set([...Object.keys(a), ...Object.keys(b)])].filter(
    (k) => k !== "model" && canonicalJson(a[k] ?? null) !== canonicalJson(b[k] ?? null),
  );
}

/** Identifies a question's passages exactly: text, order and ids. */
export const passagesHash = (sources: Source[]) => sha256(canonicalJson(sources));

const KNOWN_PROTOCOLS = [
  MARKDOWN_PROTOCOL,
  UNITS_PROTOCOL,
  UNITS2_PROTOCOL,
  UNITS3_PROTOCOL,
  CONTROL1_PROTOCOL,
];

/** The known protocol a run recorded (its prompt and fingerprint), or null if none matches. */
export const recordedProtocol = (identity: Pick<RunIdentity, "prompt" | "protocol">) =>
  KNOWN_PROTOCOLS.find(
    (p) =>
      promptIdentity(p) === identity.prompt &&
      (protocolIdentity(p) ?? undefined) === identity.protocol,
  ) ?? null;

/**
 * What a diagnostic would change from its source run, and why it can't run, if it can't. Exactly
 * the model or the answer protocol may differ, not both; every other setting must be the same,
 * and the source's prompt must be a known protocol's (a changed prompt has no name to compare).
 */
export function diagnosticChanges(
  source: Pick<RunIdentity, "prompt" | "protocol" | "answerModel">,
  current: { model: string; settings: Record<string, unknown>; protocol: AnswerProtocol },
): { changes: ("model" | "protocol")[]; from: AnswerProtocol | null; problems: string[] } {
  const problems: string[] = [];
  const from = recordedProtocol(source);
  if (!from)
    problems.push("The source run's prompt isn't a known answer protocol's: it changed since.");
  const differences = settingsDifferences(current.settings, source.answerModel.settings);
  if (differences.length)
    problems.push(
      `Settings other than the model differ from the source run: ${differences.join(", ")}`,
    );
  const changes: ("model" | "protocol")[] = [];
  if (current.model !== source.answerModel.model) changes.push("model");
  if (from && from.id !== current.protocol.id) changes.push("protocol");
  if (changes.length > 1)
    problems.push("Both the model and the answer protocol would change: compare one at a time.");
  return { changes, from, problems };
}

export interface DiagnosticItem {
  id: string;
  /** done: an outcome came back; error: the item failed; unattempted: a stop came first. */
  status: "done" | "error" | "unattempted";
  outcome?: AnswerOutcome;
  error?: string;
}

const describe = (err: unknown) =>
  err instanceof Error ? `${err.name}: ${err.message}` : String(err);

/** Errors that end the diagnostic: the budget, an accounting problem, a refused dispatch. */
const isStop = (err: unknown) =>
  err instanceof DispatchRefusedError ||
  err instanceof BudgetExceededError ||
  err instanceof SpendGuardStoppedError ||
  (err instanceof AnswerError && err.code === "accounting_error") ||
  (err instanceof Error && err.name === "BudgetNotApprovedError");

const isOverload = (err: unknown) =>
  err instanceof ProviderTimeoutError || (err instanceof ProviderError && err.retryable);

/**
 * Answers each cohort question from its stored passages, one at a time, under one dispatch gate
 * (the shared generation and token-count ceilings, and the paid 402/429 stop). A refusal or a
 * citation failure is an outcome, recorded like any other; a stop leaves the rest unattempted.
 */
export async function runAnswerDiagnostic(
  cohort: { item: EvalItem; sources: Source[] }[],
  deps: {
    chat: ChatModel;
    priceOf: (model: string) => ModelPricing;
    /** A fresh budget per question: the per-request cap stacked on the shared ledger. */
    budgetFor: () => Budget;
    limits: DispatchLimits;
    /** Stop after this many questions in a row fail with a timeout, 429 or 5xx. Default 3. */
    overloadStopAfter?: number;
    retryBackoffMs?: (retry: number) => number;
    signal?: AbortSignal;
    log?: (line: string) => void;
  },
): Promise<{
  items: DiagnosticItem[];
  stoppedBy: string | null;
  calls: { generation: number; tokenCount: number };
}> {
  const gate = new DispatchGate(deps.limits);
  const chat = gate.wrap(deps.chat);
  const overloadStopAfter = deps.overloadStopAfter ?? 3;
  const items: DiagnosticItem[] = [];
  let stoppedBy: string | null = null;
  let overloads = 0;
  for (const { item, sources } of cohort) {
    if (!stoppedBy && deps.signal?.aborted) stoppedBy = "cancelled";
    if (!stoppedBy) stoppedBy = gate.refusalFor("count"); // a new question starts with a count
    if (stoppedBy) {
      items.push({ id: item.id, status: "unattempted" });
      continue;
    }
    try {
      const outcome = await answerFromSources(
        item.question,
        sources,
        {
          chat,
          priceOf: deps.priceOf,
          budget: deps.budgetFor(),
          ...(deps.retryBackoffMs && { retryBackoffMs: deps.retryBackoffMs }),
        },
        { ...(deps.signal && { signal: deps.signal }) },
      );
      items.push({ id: item.id, status: "done", outcome });
      overloads = 0;
      deps.log?.(
        `${item.id}: ${outcome.kind}${outcome.refusalReason ? ` (${outcome.refusalReason})` : ""}`,
      );
    } catch (err) {
      if (deps.signal?.aborted || isStop(err)) {
        stoppedBy = deps.signal?.aborted ? "cancelled" : describe(err);
        items.push({ id: item.id, status: "unattempted", error: describe(err) });
        continue;
      }
      items.push({ id: item.id, status: "error", error: describe(err) });
      deps.log?.(`${item.id}: ERROR ${describe(err)}`);
      if (gate.stoppedBy) stoppedBy = gate.stoppedBy;
      overloads = isOverload(err) ? overloads + 1 : 0;
      if (!stoppedBy && overloadStopAfter > 0 && overloads >= overloadStopAfter) {
        stoppedBy = `the answer model looks overloaded: ${overloads} questions in a row failed`;
      }
    }
  }
  return {
    items,
    stoppedBy,
    calls: { generation: gate.generationCalls, tokenCount: gate.tokenCountCalls },
  };
}

/** One outcome's citation result, calls, tokens, times and costs; text only where it failed. */
export function outcomeSummary(outcome: AnswerOutcome, check: CitationCheck | null) {
  const chat = outcome.usage.chat;
  const failed = outcome.refusalReason === "validation_failed";
  return {
    kind: outcome.kind,
    refusalReason: outcome.refusalReason,
    servedBy: outcome.model.servedBy,
    citation: check && {
      ok: check.ok,
      failures: check.failures,
      sentenceCount: check.sentenceCount,
      uncitedSentences: check.uncitedSentences,
      forgedIds: check.forgedIds,
    },
    // Under the structured protocol: the format check's problems, with the unit and model text.
    ...(outcome.structured && {
      format: { protocol: outcome.structured.protocol, problems: outcome.structured.problems },
    }),
    // The text of a failure, so it can be audited; passing answers omit it. A structured reply
    // keeps the provider's JSON too, since a format failure has no rendered text.
    ...(failed && { rawText: outcome.rawText }),
    ...(failed && outcome.structured && { providerText: outcome.structured.providerText }),
    generationAttempts: countAnswerAttempts(outcome.spend.calls),
    inputTokens: chat.reduce((a, u) => a + u.inputTokens, 0),
    outputTokens: chat.reduce((a, u) => a + u.outputTokens, 0),
    totalMs: Math.round(outcome.timings.totalMs),
    generationMs: Math.round(outcome.timings.generationMs),
    listPriceUsd: outcome.costUsd.answer,
    reservationUsd: outcome.costUsd.reservation,
    guardCountedUsd: outcome.spend.countedUsd,
  };
}

/** The classes a paired comparison reports for an answerable question. */
export function pairedClass(outcome: AnswerOutcome | undefined) {
  if (!outcome) return "not answered";
  if (outcome.kind === "answer") return "answer with valid citations";
  if (outcome.refusalReason === "insufficient_evidence") return "evidence refusal";
  // A structured reply that failed its format check, apart from text that failed the citation check.
  if (outcome.refusalReason === "validation_failed")
    return outcome.structured?.problems.length ? "format failure" : "validation failure";
  return outcome.refusalReason ?? "other";
}

/** Re-checks a stored answer's raw text under the current validator, against its own passages. */
export const recheck = (outcome: AnswerOutcome) =>
  outcome.rawText === null
    ? null
    : checkCitations(
        outcome.rawText,
        outcome.sources.map((s) => s.id),
        sentencePolicyFor(outcome.structured?.protocol),
      );

/** The report's own schema: never RESULTS_SCHEMA, so eval:select can't read it as evidence. */
export const DIAGNOSTIC_SCHEMA = "answer-diagnostic-1";
