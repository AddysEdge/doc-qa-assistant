import type { ChatUsageEntry } from "../llm/chat";

export interface ModelPricing {
  inputPerMTok: number;
  outputPerMTok: number;
  /** 5-minute cache writes. Only charged when a request sets cache_control (none do yet). */
  cacheWritePerMTok?: number;
  cacheReadPerMTok?: number;
  /** Last day (UTC) this price applies. After it, pricingFor refuses to guess the new one. */
  validUntil?: string;
  /**
   * The largest prompt these rates cover, counting every input token (cache reads and writes
   * included). Above it the provider charges other rates, which aren't recorded here, so a larger
   * prompt is refused before it's sent, and a response that reports one can't be accounted for.
   */
  maxPromptTokens?: number;
  /** When this entry was read from its source, if later than PRICING_CHECKED. */
  checkedOn?: string;
}

// Standard list prices in USD per million tokens. Free-tier tokens make real charges lower,
// never higher, so budgeting at list price is safe.
export const PRICING_CHECKED = "2026-10-18";
export const PRICING_SOURCES = [
  "https://docs.voyageai.com/docs/pricing",
  "https://platform.claude.com/docs/en/about-claude/pricing",
  "https://ai.google.dev/gemini-api/docs/pricing",
];

const PRICING: Record<string, ModelPricing> = {
  "voyage-4": { inputPerMTok: 0.06, outputPerMTok: 0, checkedOn: "2026-11-15" },
  "claude-opus-5-5": {
    inputPerMTok: 4,
    outputPerMTok: 20,
    cacheWritePerMTok: 5,
    cacheReadPerMTok: 0.2,
  },
  // The M4 answer model since 2026-10-23. Prompts over 100,000 tokens cost $0.50 / $2.50
  // (cache $0.625 / $0.05); they're refused instead of priced (maxPromptTokens).
  "claude-haiku-5-5": {
    inputPerMTok: 0.1,
    outputPerMTok: 0.5,
    cacheWritePerMTok: 0.125,
    cacheReadPerMTok: 0.01,
    maxPromptTokens: 100_000,
    checkedOn: "2026-11-15",
  },
  // The M4 judge since 2026-10-23 (unvalidated until the blind labels agree).
  "claude-sonnet-5-5": {
    inputPerMTok: 2,
    outputPerMTok: 10,
    cacheWritePerMTok: 2.5,
    cacheReadPerMTok: 0.1,
    checkedOn: "2026-11-15",
  },
  // The refusal-fallback model.
  "claude-opus-4-8": {
    inputPerMTok: 5,
    outputPerMTok: 25,
    cacheWritePerMTok: 6.25,
    cacheReadPerMTok: 0.5,
  },
  // Gemini output prices include thinking tokens. Cached input is implicit caching (no writes).
  // $4 / $20 / $0.20 from 2026-12-01.
  "gemini-4-argon": {
    inputPerMTok: 2,
    outputPerMTok: 10,
    cacheReadPerMTok: 0.1,
    validUntil: "2026-11-30",
  },
  // $1.50 / $7.50 / $0.15 from 2027-01-01.
  "gemini-3.8-flash": {
    inputPerMTok: 0.75,
    outputPerMTok: 3.75,
    cacheReadPerMTok: 0.075,
    validUntil: "2026-12-31",
  },
  // The candidate eval judge. Same rates and the same 2027 increase as 3.8 Flash.
  "gemini-3.6-flash": {
    inputPerMTok: 0.75,
    outputPerMTok: 3.75,
    cacheReadPerMTok: 0.075,
    validUntil: "2026-12-31",
  },
};

/**
 * A model without a current price can't be budgeted, so asking for one is an error. That
 * includes a price past its validUntil date: it fails closed instead of using a stale rate.
 */
export function pricingFor(model: string, today = new Date()): ModelPricing {
  const pricing = PRICING[model];
  if (!pricing) throw new Error(`No price for model "${model}" in src/lib/cost/pricing.ts`);
  if (pricing.validUntil && today.toISOString().slice(0, 10) > pricing.validUntil) {
    throw new Error(
      `The price for "${model}" expired after ${pricing.validUntil}; update src/lib/cost/pricing.ts`,
    );
  }
  return pricing;
}

/** When a model's recorded price was last read from its source. */
export const pricingCheckedOn = (model: string): string =>
  pricingFor(model).checkedOn ?? PRICING_CHECKED;

export function costUsd(pricing: ModelPricing, inputTokens: number, outputTokens = 0): number {
  return (inputTokens * pricing.inputPerMTok + outputTokens * pricing.outputPerMTok) / 1_000_000;
}

/** List-price cost of a chat call, attempt by attempt, each at its own model's rates. */
export function chatCostUsd(
  usage: ChatUsageEntry[],
  priceOf: (model: string) => ModelPricing = pricingFor,
): number {
  return usage.reduce((sum, u) => {
    const p = priceOf(u.model);
    return (
      sum +
      (u.inputTokens * p.inputPerMTok +
        u.outputTokens * p.outputPerMTok +
        u.cacheCreationInputTokens * (p.cacheWritePerMTok ?? p.inputPerMTok) +
        u.cacheReadInputTokens * (p.cacheReadPerMTok ?? p.inputPerMTok)) /
        1_000_000
    );
  }, 0);
}
