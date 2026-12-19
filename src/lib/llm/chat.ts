import type { CandidateProtocolId } from "../answer/protocol";

export interface ChatRequest {
  system: string;
  userMessage: string;
  /**
   * A JSON schema the reply must follow, enforced by the provider (structured output). Only for
   * models with `structuredOutput`; others refuse the request before sending anything.
   */
  outputSchema?: Record<string, unknown>;
  signal?: AbortSignal;
}

/** Token usage for one model attempt. A refusal fallback adds a second entry. */
export interface ChatUsageEntry {
  kind: string;
  model: string;
  inputTokens: number;
  outputTokens: number;
  cacheCreationInputTokens: number;
  cacheReadInputTokens: number;
}

export interface ChatResult {
  /** All text blocks joined. Unvalidated: never send this to a browser as-is. */
  text: string;
  stopReason: string | null;
  /** Set when stopReason is "refusal" (a safety classifier or the model declined). */
  refusalCategory: string | null;
  /** The model that produced the final message (differs from the requested one after a fallback). */
  servedBy: string;
  /**
   * The response's content block types, in order (e.g. thinking, text), when the provider
   * reports them: how `text` was assembled, for diagnosis. Types only, never their content.
   */
  blocks?: string[];
  usage: ChatUsageEntry[];
}

export type ChatPhase = "thinking" | "writing";

/**
 * What a preflight is asked about. "count" starts new work, which begins with a token count and
 * needs a generation call after it; "generate" is a generation attempt (a retry included) of a
 * request whose token count already succeeded.
 */
export type ChatOperation = "count" | "generate";

export interface ChatModel {
  readonly model: string;
  readonly fallbackModel: string | null;
  /** Caps output tokens per attempt, thinking included. */
  readonly maxTokens: number;
  /**
   * Output tokens one attempt reserves. Defaults to maxTokens, for providers that enforce it;
   * more for providers reported to overshoot it (Gemini).
   */
  readonly reservedOutputTokens?: number;
  /** The request settings actually sent, for result files. Never contains keys. */
  readonly settings: Record<string, unknown>;
  /**
   * The provider enforces a request's `outputSchema` (Anthropic's output_config.format). Answers
   * then use the structured protocol (answer/protocol.ts); without it, the markdown protocol.
   */
  readonly structuredOutput?: boolean;
  /**
   * The explicit protocol opt-in. The run records it through the protocol fingerprint,
   * separately from the model identity.
   */
  readonly answerProtocol?: CandidateProtocolId;
  /**
   * Throws when `operation` mustn't start now, before anything is reserved or sent: the quota's
   * limits for the configured tier aren't verified, or a dispatch gate is closed to it. Calls
   * nothing. Wrappers that add such a condition chain to the model they wrap.
   */
  preflight?(operation: ChatOperation): void;
  /** Input tokens for this request, from the provider's own counter. */
  countInputTokens(request: ChatRequest): Promise<number>;
  generate(request: ChatRequest, onPhase?: (phase: ChatPhase) => void): Promise<ChatResult>;
}
