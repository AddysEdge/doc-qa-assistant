import { isAnswerProvider, providerKeyName, type AnswerProvider } from "../config";
import type { ThinkingLevel } from "../llm/gemini";

/** The eval harness's own settings, separate from the app's (src/lib/config.ts). */
export interface EvalConfig {
  /**
   * The ledger row (EVAL_BUDGET_NAME). The default, m4-dev, tracks free-tier usage at list price
   * and authorizes nothing paid; a paid-tier run must name its own approved row.
   */
  budgetName: string;
  requestCapUsd: number;
  /** The judge's provider (EVAL_JUDGE_PROVIDER), separate from the answer provider. */
  judgeProvider: AnswerProvider;
  /** Kept configurable: judge quality is unproven until human validation. */
  judgeModel: string;
  /** The judge provider's own key (GEMINI_API_KEY or ANTHROPIC_API_KEY); empty when unset. */
  judgeApiKey: string;
  /** Gemini's thinking level, or Anthropic's effort: low, medium or high. */
  judgeThinkingLevel: ThinkingLevel;
  judgeMaxTokens: number;
  /**
   * The rubric version (src/lib/eval/judge.ts RUBRICS); a revision is a new version. On Anthropic
   * the default is v2-schema: v2's criteria and context with a provider-enforced response schema.
   * Gemini can't enforce one, so its default stays v2. EVAL_RUBRIC=v2 reproduces v2's free-text
   * judge exactly, and EVAL_RUBRIC=v1 v1's.
   */
  rubric: string;
}

const LEVELS: readonly ThinkingLevel[] = ["low", "medium", "high"];

/** The default judge of each provider: Gemini's free model, or Sonnet 5.5 on Anthropic. */
const JUDGE_MODELS: Record<AnswerProvider, string> = {
  gemini: "gemini-3.6-flash",
  anthropic: "claude-sonnet-5-5",
};

export function readEvalConfig(env: Record<string, string | undefined> = process.env): EvalConfig {
  const providerName = env.EVAL_JUDGE_PROVIDER?.trim() || "gemini";
  if (!isAnswerProvider(providerName))
    throw new Error("EVAL_JUDGE_PROVIDER must be gemini or anthropic");
  const judgeProvider: AnswerProvider = providerName;
  const level = (env.EVAL_JUDGE_THINKING?.trim() || "medium") as ThinkingLevel;
  if (!LEVELS.includes(level))
    throw new Error(`EVAL_JUDGE_THINKING must be one of ${LEVELS.join(", ")}`);
  const number = (name: string, fallback: number) => {
    const value = env[name]?.trim() ? Number(env[name]) : fallback;
    if (!Number.isFinite(value) || value <= 0) throw new Error(`${name} must be a positive number`);
    return value;
  };
  return {
    budgetName: env.EVAL_BUDGET_NAME?.trim() || "m4-dev",
    requestCapUsd: number("EVAL_REQUEST_CAP_USD", 0.6),
    judgeProvider,
    judgeModel: env.EVAL_JUDGE_MODEL?.trim() || JUDGE_MODELS[judgeProvider],
    judgeApiKey: env[providerKeyName(judgeProvider)]?.trim() ?? "",
    judgeThinkingLevel: level,
    judgeMaxTokens: number("EVAL_JUDGE_MAX_TOKENS", 8192),
    rubric: env.EVAL_RUBRIC?.trim() || (judgeProvider === "anthropic" ? "v2-schema" : "v2"),
  };
}
