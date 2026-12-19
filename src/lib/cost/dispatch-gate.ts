import type { ChatModel, ChatOperation } from "../llm/chat";
import { ProviderError } from "../llm/errors";
import type { QuotaTier } from "./quota";
import { wasNotDispatched } from "./spend-guard";

/**
 * Statuses that end a paid-tier run at once: 402 (the prepaid balance is empty) and 429 (a
 * limit was reached, so the recorded limits or the pacing are wrong). The free tier keeps
 * retrying 429s and 5xx as before.
 */
export const stopStatusesFor = (tier: QuotaTier): readonly number[] =>
  tier === "paid" ? [402, 429] : [];

/**
 * With a provider-enforced response schema (the schema judge), a 400 ends the run as well: the
 * provider refused the request itself, its schema say, so every later request would be refused
 * the same way. The call is saved with its accounting and never retried.
 */
export const stopStatusesWithSchema = (tier: QuotaTier): readonly number[] => [
  ...stopStatusesFor(tier),
  400,
];

/**
 * What one invocation may still send to the model provider (the paid trial's controls). Every
 * model wrapped with the same gate shares it: answers, verdicts, provider retries,
 * malformed-verdict retries and verdicts of answers saved earlier all count.
 */
export interface DispatchLimits {
  /** Most generation attempts (generate calls that reach the provider). Unset: no ceiling. */
  maxGenerationCalls?: number;
  /** Most token-count attempts. Unset: no ceiling. */
  maxTokenCountCalls?: number;
  /**
   * Provider statuses that end the invocation (402 and 429 on the paid tier): the call that got
   * one isn't retried, and no other call starts. Empty or unset on the free tier, whose retries
   * stay as they were.
   */
  stopOnStatus?: readonly number[];
}

/** The gate refused a call before anything was reserved or sent: no quota, no spending. */
export class DispatchRefusedError extends Error {
  readonly dispatched = false;
  readonly retryable = false;
  constructor(reason: string) {
    super(`Not sent: ${reason}`);
    this.name = "DispatchRefusedError";
  }
}

/**
 * The provider's answer was a status that ends the invocation. The request was sent, so it keeps
 * its quota entry and is counted at its full reservation; it's never retried.
 */
export class ProviderStopError extends ProviderError {
  constructor(cause: ProviderError) {
    super(`${cause.message} (status ${cause.status} ends this run)`, cause.status, false, {
      cause,
    });
    this.name = "ProviderStopError";
  }
}

export class DispatchGate {
  private generations = 0;
  private counts = 0;
  private stop: string | null = null;

  constructor(private readonly limits: DispatchLimits = {}) {}

  /** Generation attempts sent so far (a refused or unsent attempt isn't one). */
  get generationCalls(): number {
    return this.generations;
  }

  get tokenCountCalls(): number {
    return this.counts;
  }

  /** The stopping status, once a provider returned one. */
  get stoppedBy(): string | null {
    return this.stop;
  }

  /**
   * Why `operation` may not start now, or null.
   * - A stopping status closes both.
   * - The generation ceiling closes both: a token count would be followed by nothing.
   * - The token-count ceiling closes token counts only. A request whose count already succeeded
   *   may still generate, retries included, while generation calls remain.
   * Starting new work is asking about "count", since every request begins with one.
   */
  refusalFor(operation: ChatOperation): string | null {
    if (this.stop) return this.stop;
    const { maxGenerationCalls: maxGen, maxTokenCountCalls: maxCount } = this.limits;
    if (maxGen !== undefined && this.generations >= maxGen)
      return `the ceiling of ${maxGen} generation call(s) was reached`;
    if (operation === "count" && maxCount !== undefined && this.counts >= maxCount)
      return `the ceiling of ${maxCount} token-count call(s) was reached`;
    return null;
  }

  /** Throws, sending nothing, when `operation` may not start. */
  check(operation: ChatOperation): void {
    const reason = this.refusalFor(operation);
    if (reason) throw new DispatchRefusedError(reason);
  }

  /** The provider's error, turned into a stop when its status ends the invocation. */
  private observe(err: unknown): unknown {
    if (
      err instanceof ProviderError &&
      err.status !== undefined &&
      this.limits.stopOnStatus?.includes(err.status)
    ) {
      this.stop ??= `the provider returned ${err.status}, which ends this run`;
      return err instanceof ProviderStopError ? err : new ProviderStopError(err);
    }
    return err;
  }

  /** The model behind this gate: each call is checked first, and counted once it's sent. */
  wrap(chat: ChatModel): ChatModel {
    const preflight = (operation: ChatOperation) => {
      this.check(operation);
      chat.preflight?.(operation);
    };
    return {
      ...chat,
      preflight,
      countInputTokens: async (request) => {
        preflight("count");
        this.counts++;
        try {
          return await chat.countInputTokens(request);
        } catch (err) {
          if (wasNotDispatched(err)) this.counts--;
          throw this.observe(err);
        }
      },
      generate: async (request, onPhase) => {
        preflight("generate");
        this.generations++;
        try {
          return await chat.generate(request, onPhase);
        } catch (err) {
          if (wasNotDispatched(err)) this.generations--; // refused by the quota, or cancelled first
          throw this.observe(err);
        }
      },
    };
  }
}
