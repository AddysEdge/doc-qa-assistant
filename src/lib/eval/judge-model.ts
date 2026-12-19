import type { Pool } from "pg";
import { billingTierFor, ConfigError, providerKeyName } from "../config";
import { QuotaTracker, quotaGroupFor, withQuota, type QuotaTier } from "../cost/quota";
import { createAnthropicChatModel } from "../llm/anthropic";
import type { ChatModel } from "../llm/chat";
import { createGeminiChatModel } from "../llm/gemini";
import type { EvalConfig } from "./eval-config";

/**
 * The judge's chat model on its own provider, with that provider's own key, whatever the answer
 * provider is. Gemini runs behind its quota on the configured tier and replies in JSON mode;
 * Anthropic is paid, runs with its documented effort and no refusal fallback (a fallback would
 * be a different judge). The rubric and its JSON contract are the same either way.
 */
export function createJudgeChat(
  config: EvalConfig,
  options: { geminiTier: QuotaTier; timeoutMs: number; pool: Pool; fetchFn?: typeof fetch },
): ChatModel {
  if (!config.judgeApiKey) {
    throw new ConfigError([
      `${providerKeyName(config.judgeProvider)} is not set (the judge runs on ${config.judgeProvider})`,
    ]);
  }
  const { judgeModel: model, judgeMaxTokens: maxTokens, judgeThinkingLevel: level } = config;
  const fetchFn = options.fetchFn ? { fetchFn: options.fetchFn } : {};
  if (config.judgeProvider === "anthropic") {
    return createAnthropicChatModel({
      apiKey: config.judgeApiKey,
      model,
      fallbackModel: null,
      maxTokens,
      effort: level,
      timeoutMs: options.timeoutMs,
      ...fetchFn,
    });
  }
  return withQuota(
    createGeminiChatModel({
      apiKey: config.judgeApiKey,
      model,
      maxTokens,
      thinkingLevel: level,
      timeoutMs: options.timeoutMs,
      responseMimeType: "application/json",
      ...fetchFn,
    }),
    new QuotaTracker(options.pool, quotaGroupFor(model, options.geminiTier)),
  );
}

/** Whether the judge's calls are billed: always for Anthropic, GEMINI_TIER for Gemini. */
export const judgeBillingTier = (config: EvalConfig, geminiTier: QuotaTier): QuotaTier =>
  billingTierFor(config.judgeProvider, geminiTier);
