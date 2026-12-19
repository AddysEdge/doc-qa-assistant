import type { ChatModel, ChatRequest, ChatResult } from "../../src/lib/llm/chat";

type Script = (
  request: ChatRequest,
  call: number,
) => Partial<ChatResult> | Promise<Partial<ChatResult>>;

/**
 * A scripted stand-in for Opus. Each generate() call runs `script`, which returns the parts of
 * the result it wants to set; the rest defaults to a normal, priced Opus 5.5 response.
 */
export function createFakeChat(
  script: Script,
  options: { maxTokens?: number; fallbackModel?: string | null; structuredOutput?: boolean } = {},
) {
  const stats = {
    counts: 0,
    generates: 0,
    requests: [] as ChatRequest[],
    countRequests: [] as ChatRequest[],
  };
  const chat: ChatModel = {
    model: "claude-opus-5-5",
    fallbackModel: options.fallbackModel ?? null,
    maxTokens: options.maxTokens ?? 1000,
    settings: { fake: true },
    ...(options.structuredOutput && { structuredOutput: true }),
    async countInputTokens(request) {
      stats.counts++;
      stats.countRequests.push(request);
      return Math.ceil((request.system.length + request.userMessage.length) / 4);
    },
    async generate(request, onPhase) {
      stats.generates++;
      stats.requests.push(request);
      onPhase?.("thinking");
      onPhase?.("writing");
      const result = await script(request, stats.generates);
      return {
        text: "",
        stopReason: "end_turn",
        refusalCategory: null,
        servedBy: "claude-opus-5-5",
        usage: [
          {
            kind: "message",
            model: "claude-opus-5-5",
            inputTokens: 1000,
            outputTokens: 100,
            cacheCreationInputTokens: 0,
            cacheReadInputTokens: 0,
          },
        ],
        ...result,
      };
    },
  };
  return { chat, stats };
}
