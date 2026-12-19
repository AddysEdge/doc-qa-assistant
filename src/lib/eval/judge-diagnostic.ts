import { appendFile, mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { AnswerError } from "../answer/answer";
import { DispatchGate, DispatchRefusedError, type DispatchLimits } from "../cost/dispatch-gate";
import type { ModelPricing } from "../cost/pricing";
import { BudgetExceededError, SpendGuardStoppedError, type Budget } from "../cost/spend-guard";
import {
  judgeAnswer,
  judgeId,
  judgeMetadataOf,
  parseVerdict,
  type Judge,
  type JudgeInput,
  type JudgeReply,
  type Rubric,
} from "./judge";

// A judge-reply diagnostic (M4-PLAN): the production judge asked again on stored grading
// inputs, each limited to one generation call and one token count, with every reply's exact text
// kept privately (notes/, gitignored) and only its structure reported. It saves no judgment and
// isn't eval evidence: its report's schema is its own.

/** The report's own schema: never RESULTS_SCHEMA, so eval:select can't read it as evidence. */
export const JUDGE_DIAGNOSTIC_SCHEMA = "judge-diagnostic-1";

/** Where captured replies go: under notes/, which is private and gitignored. */
export const CAPTURE_ROOT = path.join("notes", "judge-diagnostics");

export type ReplyCategory =
  | "valid" // the production parser accepts it
  | "empty"
  | "wrong_shape" // valid JSON, but not the verdict's exact shape
  | "fenced_json_variant" // one JSON object, with only code-fence markers the parser doesn't strip
  | "prose_around_json" // one JSON object, with other text before or after it
  | "multiple_json_objects"
  | "invalid_json_syntax" // braces, but no object that parses
  | "no_json_object"; // no brace at all, such as prose only

/** Structure only: never the reply's text, a verdict's values, or anything quoted from it. */
export interface ReplyStructure {
  category: ReplyCategory;
  chars: number;
  lines: number;
  /** Code-fence markers' language tags, in order ("" for a bare fence). */
  fenceTags: string[];
  /** Non-whitespace characters outside the one JSON object, when there is one. */
  charsBefore: number | null;
  charsAfter: number | null;
  /** Whether the JSON object, taken alone, would pass the production parser's shape check. */
  objectHasVerdictShape: boolean | null;
  topLevelObjects: number;
}

const FENCE = /^\s*```\s*([^\s`]*)/;

/** Top-level {...} spans, by brace depth outside strings. */
function objectSpans(text: string): [number, number][] {
  const spans: [number, number][] = [];
  let depth = 0;
  let start = -1;
  let inString = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i]!;
    if (inString) {
      if (c === "\\") i++;
      else if (c === '"') inString = false;
      continue;
    }
    if (c === '"' && depth > 0) inString = true;
    else if (c === "{") {
      if (depth === 0) start = i;
      depth++;
    } else if (c === "}" && depth > 0) {
      depth--;
      if (depth === 0) spans.push([start, i + 1]);
    }
  }
  return spans;
}

const nonWhitespace = (text: string) => text.replace(/\s/g, "").length;

/**
 * Classifies a reply by structure, against the production parser: what it would have taken to
 * read it, never what it says. Nothing returned holds the reply's text.
 */
export function classifyReply(text: string, input: JudgeInput, rubric: Rubric): ReplyStructure {
  const lines = text.split(/\r?\n/);
  const fenceTags = lines.flatMap((l) => {
    const m = FENCE.exec(l);
    return m ? [m[1]!] : [];
  });
  const base = { chars: text.length, lines: lines.length, fenceTags };
  const spans = objectSpans(text);
  const none = { charsBefore: null, charsAfter: null, objectHasVerdictShape: null };
  if (typeof parseVerdict(text, input, rubric) !== "string")
    return {
      ...base,
      category: "valid",
      ...none,
      objectHasVerdictShape: true,
      topLevelObjects: spans.length,
    };
  if (text.trim() === "") return { ...base, category: "empty", ...none, topLevelObjects: 0 };
  let whole: unknown;
  try {
    whole = JSON.parse(text.trim().replace(/^```(?:json)?\s*|\s*```$/g, ""));
  } catch {
    whole = undefined;
  }
  if (whole !== undefined)
    return { ...base, category: "wrong_shape", ...none, topLevelObjects: spans.length };
  if (spans.length === 0) {
    const category = text.includes("{") ? "invalid_json_syntax" : "no_json_object";
    return { ...base, category, ...none, topLevelObjects: 0 };
  }
  if (spans.length > 1)
    return { ...base, category: "multiple_json_objects", ...none, topLevelObjects: spans.length };
  const [start, end] = spans[0]!;
  let object: unknown;
  try {
    object = JSON.parse(text.slice(start, end));
  } catch {
    return { ...base, category: "invalid_json_syntax", ...none, topLevelObjects: 1 };
  }
  // Outside the object: fence markers only, or other text too?
  const outside = (s: string) =>
    s
      .split(/\r?\n/)
      .filter((l) => !FENCE.test(l))
      .join("\n");
  const before = nonWhitespace(text.slice(0, start));
  const after = nonWhitespace(text.slice(end));
  const prose =
    nonWhitespace(outside(text.slice(0, start))) + nonWhitespace(outside(text.slice(end)));
  return {
    ...base,
    category: prose === 0 ? "fenced_json_variant" : "prose_around_json",
    charsBefore: before,
    charsAfter: after,
    objectHasVerdictShape: typeof parseVerdict(JSON.stringify(object), input, rubric) !== "string",
    topLevelObjects: 1,
  };
}

/** One captured reply, as stored privately: its text, and what diagnosis needs around it. */
export interface CapturedReply extends JudgeReply {
  capturedAt: string;
  runId: string;
  itemId: string;
  judgeId: string;
  inputHash: string;
  /** The label task it answered, for a calibration verdict. */
  taskId?: string;
  /** The parser policy the reply was read under. */
  parserPolicy?: { id: string; fingerprint: string };
}

/** A name that's safe as a file name on Windows too: "calibration:d024" → "calibration_d024". */
export const safeName = (name: string) => name.replace(/[^A-Za-z0-9._-]/g, "_");

/**
 * Where one run's replies go inside an invocation's capture folder. One invocation can judge the
 * same item in several runs (the smoke noise repetitions), so each run gets its own subfolder: in
 * one shared folder, the second run's reply for an item collided with the first run's file, and
 * the write-once save turned a paid verdict into an error.
 */
export const runCaptureDir = (dir: string, runId: string) =>
  path.join(dir, `run-${safeName(runId.slice(0, 12))}`);

/** Writes a captured reply under `dir` (notes/judge-diagnostics/<stamp>/), once. Prints nothing. */
export async function saveCapture(dir: string, reply: CapturedReply): Promise<string> {
  await mkdir(dir, { recursive: true });
  const file = path.join(dir, `${safeName(reply.itemId)}-attempt-${reply.attempt}.json`);
  await writeFile(file, JSON.stringify(reply, null, 2) + "\n", { flag: "wx" });
  return file;
}

/**
 * Appends records to a private JSON-lines history under `dir`, such as error records about to
 * be replaced by a retry: lines are only ever added. Prints nothing.
 */
export async function appendHistory(dir: string, entries: object[]): Promise<string> {
  await mkdir(dir, { recursive: true });
  const file = path.join(dir, "history.jsonl");
  await appendFile(file, entries.map((e) => JSON.stringify(e) + "\n").join(""));
  return file;
}

const describe = (err: unknown) =>
  err instanceof Error ? `${err.name}: ${err.message}` : String(err);

// The parser's problems quote nothing from a reply, except a "rubric" field's value: drop it.
const sanitize = (problem: string) =>
  problem.replace(/rubric is .*?, expected/s, "rubric is another value, expected");

/** Errors that end the diagnostic: the budget, an accounting problem, a refused dispatch. */
const isStop = (err: unknown) =>
  err instanceof DispatchRefusedError ||
  err instanceof BudgetExceededError ||
  err instanceof SpendGuardStoppedError ||
  (err instanceof AnswerError && err.code === "accounting_error") ||
  (err instanceof Error && err.name === "BudgetNotApprovedError");

export interface DiagnosticTarget {
  itemId: string;
  input: JudgeInput;
  inputHash: string;
}

/** What a report may say about one item: structure, calls and costs, never text or verdicts. */
export interface ItemDiagnosis {
  itemId: string;
  inputHash: string;
  status: "replied" | "unattempted" | "error";
  replies: (Omit<JudgeReply, "text" | "parseProblem"> & {
    parseProblem: string | null;
    structure: ReplyStructure;
  })[];
  calls: { generation: number; tokenCount: number };
  guardCountedUsd: number;
  /** An error's class and the parser's own problem text (which quotes no reply), if any. */
  error: string | null;
}

/**
 * Asks the judge once per target on its exact stored input: each target under its own gate (one
 * generation call and one token count, so neither a provider retry nor the judge's
 * malformed-reply retry can add a call), all under one shared gate (the invocation's ceilings
 * and the paid stop). Every reply is captured before anything else; nothing is saved as a
 * judgment.
 */
export async function runJudgeDiagnostic(
  targets: DiagnosticTarget[],
  deps: {
    judge: Judge;
    runId: string;
    budgetFor: () => Budget;
    priceOf: (model: string) => ModelPricing;
    limits: DispatchLimits;
    save: (reply: CapturedReply) => Promise<unknown>;
    signal?: AbortSignal;
    now?: () => Date;
  },
): Promise<{
  items: ItemDiagnosis[];
  stoppedBy: string | null;
  calls: { generation: number; tokenCount: number };
}> {
  const shared = new DispatchGate(deps.limits);
  const key = judgeId(deps.judge);
  const now = deps.now ?? (() => new Date());
  const items: ItemDiagnosis[] = [];
  let stoppedBy: string | null = null;
  for (const target of targets) {
    const diagnosis: ItemDiagnosis = {
      itemId: target.itemId,
      inputHash: target.inputHash,
      status: "unattempted",
      replies: [],
      calls: { generation: 0, tokenCount: 0 },
      guardCountedUsd: 0,
      error: null,
    };
    items.push(diagnosis);
    if (!stoppedBy) stoppedBy = deps.signal?.aborted ? "cancelled" : shared.refusalFor("count");
    if (stoppedBy) continue;
    const own = new DispatchGate({ maxGenerationCalls: 1, maxTokenCountCalls: 1 });
    // The provider's last error, so a failure whose retry the item's limit refused is reported
    // as itself rather than as that refusal.
    let providerError: string | null = null;
    const inner = shared.wrap(deps.judge.chat);
    const observed = <T>(call: () => Promise<T>) =>
      call().catch((err: unknown) => {
        if (!(err instanceof DispatchRefusedError)) providerError = describe(err);
        throw err;
      });
    const chat = own.wrap({
      ...inner,
      countInputTokens: (request) => observed(() => inner.countInputTokens(request)),
      generate: (request, onPhase) => observed(() => inner.generate(request, onPhase)),
    });
    const capture = async (reply: JudgeReply) => {
      await deps.save({
        ...reply,
        capturedAt: now().toISOString(),
        runId: deps.runId,
        itemId: target.itemId,
        judgeId: key,
        inputHash: target.inputHash,
      });
      const { text, ...rest } = reply;
      diagnosis.replies.push({
        ...rest,
        parseProblem: rest.parseProblem && sanitize(rest.parseProblem),
        structure: classifyReply(text, target.input, deps.judge.rubric),
      });
    };
    try {
      const judged = await judgeAnswer(target.input, {
        judge: { ...deps.judge, chat },
        budget: deps.budgetFor(),
        priceOf: deps.priceOf,
        capture,
        ...(deps.signal && { signal: deps.signal }),
      });
      diagnosis.guardCountedUsd = judged.countedUsd;
    } catch (err) {
      diagnosis.guardCountedUsd = judgeMetadataOf(err)?.countedUsd ?? 0;
      // The item's own gate refusing a further attempt is its limit doing its job, never a stop:
      // after a reply that's no error at all; without one, the error is what the provider said.
      // Anything else is recorded, and a budget, accounting, shared-gate, paid-status or
      // cancellation stop ends the run.
      const ownLimit = err instanceof DispatchRefusedError && own.refusalFor("count") !== null;
      if (!ownLimit) diagnosis.error = sanitize(describe(err));
      else if (!diagnosis.replies.length)
        diagnosis.error = sanitize(
          providerError ? `${providerError} (no retry: one call per item)` : describe(err),
        );
      if (deps.signal?.aborted) stoppedBy = "cancelled";
      else if (shared.stoppedBy) stoppedBy = shared.stoppedBy;
      else if (!ownLimit && isStop(err)) stoppedBy = diagnosis.error;
    }
    diagnosis.calls = { generation: own.generationCalls, tokenCount: own.tokenCountCalls };
    diagnosis.status = diagnosis.replies.length ? "replied" : "error";
  }
  return {
    items,
    stoppedBy,
    calls: { generation: shared.generationCalls, tokenCount: shared.tokenCountCalls },
  };
}
