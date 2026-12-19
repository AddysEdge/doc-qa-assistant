import type { CandidateProtocolId } from "./answer/protocol";
import type { QuotaTier } from "./cost/quota";
import type { Effort } from "./llm/anthropic";

export type AnswerProvider = "gemini" | "anthropic";

// Per-provider settings. Gemini's thinking levels are a subset of Anthropic's efforts.
const PROVIDERS: Record<
  AnswerProvider,
  { keyName: string; model: string; effort: Effort; efforts: readonly Effort[]; maxTokens: number }
> = {
  gemini: {
    keyName: "GEMINI_API_KEY",
    model: "gemini-3.8-flash", // has a free tier; gemini-4-argon is paid only
    effort: "low",
    efforts: ["low", "medium", "high"],
    maxTokens: 8192,
  },
  anthropic: {
    keyName: "ANTHROPIC_API_KEY",
    model: "claude-opus-5-5",
    effort: "medium",
    efforts: ["low", "medium", "high", "xhigh", "max"],
    maxTokens: 4000,
  },
};

/** The environment variable holding each provider's API key. */
export const providerKeyName = (provider: AnswerProvider): string => PROVIDERS[provider].keyName;

export const isAnswerProvider = (name: string): name is AnswerProvider =>
  Object.hasOwn(PROVIDERS, name);

/**
 * Whether a provider's calls are billed. Anthropic's API has no free tier: every call is paid from
 * prepaid credits. Gemini's depends on the project's billing, which GEMINI_TIER states.
 */
export const billingTierFor = (provider: AnswerProvider, geminiTier: QuotaTier): QuotaTier =>
  provider === "anthropic" ? "paid" : geminiTier;

/**
 * The server-side refusal fallback each Anthropic model gets by default. Only the model it was
 * designed and tested for has one; any other model (Haiku 5.5 has none at all) runs without, and
 * naming a fallback for it is a configuration error.
 */
const REFUSAL_FALLBACKS: Readonly<Record<string, string>> = {
  "claude-opus-5-5": "claude-opus-4-8",
};

/** Everything the answering path needs from the environment. Read on the server only. */
export interface AppConfig {
  databaseUrl: string;
  voyageApiKey: string;
  embedModel: string;
  answerProvider: AnswerProvider;
  /** GEMINI_API_KEY or ANTHROPIC_API_KEY, whichever the provider needs. */
  answerApiKey: string;
  answerModel: string;
  /** Anthropic's server-side refusal fallback; always null for Gemini. */
  fallbackModel: string | null;
  /** Anthropic effort, or Gemini thinking level. */
  effort: Effort;
  /**
   * The structured answer protocol. Anthropic uses answer-units-1 by default.
   */
  answerProtocol: "answer-units-1" | CandidateProtocolId;
  maxTokens: number;
  timeoutMs: number;
  /**
   * Gemini's billing tier (GEMINI_TIER): which recorded limits the quota enforces. "free" is the
   * default. "paid" sends nothing until that tier's limits are verified for this project.
   */
  geminiTier: QuotaTier;
  /** Whether the answer provider bills its calls (billingTierFor): always paid for Anthropic. */
  billing: QuotaTier;
  /** The Postgres ledger row holding the approved total (SPEC decision 4). */
  budgetName: string;
  /** Per-request cap, stacked on top of the approved total. */
  requestCapUsd: number;
  k: number;
  retrievalMode: "hybrid" | "vector";
  /** The deployed demo's daily cap on the budget (DAILY_CAP_USD); null when unset. */
  dailyCapUsd: number | null;
  /**
   * The deployed demo's per-IP limit (SPEC §4.9), keyed on the one header Caddy sets; null when
   * no limit is set. No other forwarded header is trusted.
   */
  rateLimit: { perMinute: number | null; perDay: number | null; clientIpHeader: string } | null;
}

export class ConfigError extends Error {
  constructor(problems: string[]) {
    super(`Missing or invalid settings in .env: ${problems.join("; ")}`);
    this.name = "ConfigError";
  }
}

/**
 * Ledger rows created to track free-tier usage at list price (SPEC decisions 3 and 4). Their
 * amounts aren't payments and they authorize nothing paid, so paid calls can't reserve against
 * them: paid usage needs its own approved row.
 */
export const FREE_TIER_BUDGETS: readonly string[] = ["m3-dev", "m4-dev"];

/** Why this budget can't fund calls on this tier, or null when it can. */
export function paidBudgetProblem(budget: string, tier: QuotaTier): string | null {
  return tier === "paid" && FREE_TIER_BUDGETS.includes(budget)
    ? `"${budget}" tracks free-tier usage only; paid calls need their own approved budget row`
    : null;
}

export function readAppConfig(env: Record<string, string | undefined> = process.env): AppConfig {
  const problems: string[] = [];
  const required = (name: string) => {
    const value = env[name]?.trim();
    if (!value) problems.push(`${name} is not set`);
    return value ?? "";
  };
  const number = (name: string, fallback: number, min: number, max: number) => {
    const value = env[name]?.trim() ? Number(env[name]) : fallback;
    if (!Number.isFinite(value) || value < min || value > max) {
      problems.push(`${name} must be a number from ${min} to ${max}`);
    }
    return value;
  };
  /** An optional setting: null when unset, checked like `number` when set. */
  const optional = (name: string, min: number, max: number, integer = false) => {
    if (!env[name]?.trim()) return null;
    const value = number(name, 0, min, max);
    if (integer && !Number.isInteger(value)) problems.push(`${name} must be a whole number`);
    return value;
  };

  const providerName = env.ANSWER_PROVIDER?.trim() || "gemini";
  if (!isAnswerProvider(providerName)) {
    problems.push(`ANSWER_PROVIDER must be one of ${Object.keys(PROVIDERS).join(", ")}`);
  }
  const answerProvider: AnswerProvider = providerName === "anthropic" ? "anthropic" : "gemini";
  const provider = PROVIDERS[answerProvider];
  const effort = (env.ANSWER_EFFORT?.trim() || provider.effort) as Effort;
  if (!provider.efforts.includes(effort)) {
    problems.push(`ANSWER_EFFORT must be one of ${provider.efforts.join(", ")}`);
  }
  const answerModel = env.ANSWER_MODEL?.trim() || provider.model;
  const protocolSetting = env.ANSWER_PROTOCOL?.trim() || "answer-units-1";
  const protocols = [
    "answer-units-1",
    "answer-units-2",
    "answer-units-3",
    "answer-units-4",
    "answer-units-3-control-1",
  ] as const;
  const answerProtocol = protocols.find((p) => p === protocolSetting) ?? "answer-units-1";
  if (!protocols.some((p) => p === protocolSetting)) {
    problems.push(`ANSWER_PROTOCOL must be one of ${protocols.join(", ")}`);
  } else if (answerProtocol !== "answer-units-1" && answerProvider !== "anthropic") {
    problems.push(
      `ANSWER_PROTOCOL=${answerProtocol} needs structured output: ANSWER_PROVIDER=anthropic`,
    );
  }
  const fallbackSetting = env.ANSWER_FALLBACK_MODEL?.trim();
  let fallbackModel: string | null = null;
  if (answerProvider === "anthropic") {
    const designed = REFUSAL_FALLBACKS[answerModel];
    const fallback = fallbackSetting || designed || "none";
    fallbackModel = fallback === "none" ? null : fallback;
    if (fallbackModel && !designed) {
      problems.push(`ANSWER_FALLBACK_MODEL: ${answerModel} has no refusal fallback here; set none`);
    }
  } else if (fallbackSetting && fallbackSetting !== "none") {
    problems.push("ANSWER_FALLBACK_MODEL only works with ANSWER_PROVIDER=anthropic");
  }

  const tierName = env.GEMINI_TIER?.trim() || "free";
  if (tierName !== "free" && tierName !== "paid") problems.push("GEMINI_TIER must be free or paid");
  if (tierName === "paid" && answerProvider !== "gemini") {
    problems.push("GEMINI_TIER=paid only applies with ANSWER_PROVIDER=gemini");
  }
  const geminiTier: QuotaTier = tierName === "paid" ? "paid" : "free";
  const billing = billingTierFor(answerProvider, geminiTier);
  const budgetProblem = paidBudgetProblem(env.ANSWER_BUDGET_NAME?.trim() ?? "", billing);
  if (budgetProblem) problems.push(`ANSWER_BUDGET_NAME: ${budgetProblem}`);

  const perMinute = optional("RATE_LIMIT_PER_MINUTE", 1, 1000, true);
  const perDay = optional("RATE_LIMIT_PER_DAY", 1, 100_000, true);
  const clientIpHeader = env.CLIENT_IP_HEADER?.trim().toLowerCase() ?? "";
  if ((perMinute !== null || perDay !== null) && !clientIpHeader) {
    // Without it every visitor would share one bucket: a misconfiguration, not a per-IP limit.
    problems.push("CLIENT_IP_HEADER must name the header the proxy sets when a rate limit is set");
  }

  const retrievalMode = env.RETRIEVAL_MODE?.trim() || "hybrid";
  if (retrievalMode !== "hybrid" && retrievalMode !== "vector") {
    problems.push("RETRIEVAL_MODE must be hybrid or vector");
  }

  const config: AppConfig = {
    databaseUrl: required("DATABASE_URL"),
    voyageApiKey: required("VOYAGE_API_KEY"),
    embedModel: required("EMBED_MODEL"),
    answerProvider,
    answerApiKey: required(provider.keyName),
    answerModel,
    fallbackModel,
    effort,
    answerProtocol,
    maxTokens: number("ANSWER_MAX_TOKENS", provider.maxTokens, 256, 32768),
    timeoutMs: number("ANSWER_TIMEOUT_MS", 90_000, 5_000, 300_000),
    geminiTier,
    billing,
    budgetName: required("ANSWER_BUDGET_NAME"),
    requestCapUsd: number("REQUEST_CAP_USD", 0.6, 0.01, 5),
    k: number("RETRIEVAL_K", 8, 1, 20),
    retrievalMode: retrievalMode === "vector" ? "vector" : "hybrid",
    dailyCapUsd: optional("DAILY_CAP_USD", 0.01, 100),
    rateLimit: perMinute !== null || perDay !== null ? { perMinute, perDay, clientIpHeader } : null,
  };
  if (problems.length > 0) throw new ConfigError(problems);
  return config;
}

/**
 * The app never serves a deliberately degraded control protocol: it exists only to measure the
 * quality gate (answer/protocol.ts). Called when the server context is built.
 */
export function assertServingProtocol(config: Pick<AppConfig, "answerProtocol">): void {
  if (config.answerProtocol === "answer-units-3-control-1")
    throw new ConfigError([
      "ANSWER_PROTOCOL=answer-units-3-control-1 is an eval-only control; the app never serves it",
    ]);
}
