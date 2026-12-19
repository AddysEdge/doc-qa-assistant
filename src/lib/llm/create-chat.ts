import { ConfigError, type AppConfig } from "../config";
import { createAnthropicChatModel } from "./anthropic";
import type { ChatModel } from "./chat";
import { createGeminiChatModel, type ThinkingLevel } from "./gemini";

/** The answer model the config asks for. readAppConfig has already validated the settings. */
export function createChatModel(config: AppConfig): ChatModel {
  const { answerApiKey: apiKey, answerModel: model, maxTokens, timeoutMs } = config;
  if (config.answerProvider === "gemini") {
    if (config.answerProtocol === "answer-units-4")
      throw new ConfigError(["ANSWER_PROTOCOL=answer-units-4 needs structured output"]);
    const thinkingLevel = config.effort as ThinkingLevel; // validated: low, medium or high
    return createGeminiChatModel({ apiKey, model, maxTokens, thinkingLevel, timeoutMs });
  }
  const chat = createAnthropicChatModel({
    apiKey,
    model,
    fallbackModel: config.fallbackModel,
    maxTokens,
    effort: config.effort,
    timeoutMs,
  });
  // Candidate protocols are opt-in only; without one, answers use answer-units-1 as before.
  return config.answerProtocol === "answer-units-1"
    ? chat
    : { ...chat, answerProtocol: config.answerProtocol };
}
