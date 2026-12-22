import { DispatchRefusedError } from "../../lib/cost/dispatch-gate";
import { wasNotDispatched } from "../../lib/cost/spend-guard";
import type { ChatModel } from "../../lib/llm/chat";
import type { Embedder } from "../../lib/llm/embedder";
import { ProviderError } from "../../lib/llm/errors";
import { LIMITS } from "./search-docs";

/** The provider operations one agentic request can make. Each has its own ceiling. */
export type ProviderCall = keyof typeof LIMITS.calls;

/**
 * One request's ceilings on what reaches a provider, checked at every attempt, retries included.
 * The loop's own limits should always end it first; these hold even if it's wrong.
 *
 * An attempt over its ceiling isn't sent, so the spend guard settles it at $0. A retryable
 * failure with no retry left is passed on as the same failure marked final, so callWithBudget
 * ends the call at once with the provider's own error.
 */
export class CallCeilings {
  /** Attempts sent so far. */
  readonly sent: Record<ProviderCall, number> = {
    embedding: 0,
    tokenCount: 0,
    decision: 0,
    answer: 0,
  };
  retries = 0;

  async #attempt<T>(kind: ProviderCall, retry: boolean, send: () => Promise<T>): Promise<T> {
    if (this.sent[kind] >= LIMITS.calls[kind]) {
      throw new DispatchRefusedError(
        `one request's ceiling of ${LIMITS.calls[kind]} ${kind} call(s) was reached`,
      );
    }
    this.sent[kind]++;
    try {
      return await send();
    } catch (err) {
      if (wasNotDispatched(err)) this.sent[kind]--;
      if (!(err instanceof ProviderError) || !err.retryable) throw err;
      if (retry && this.retries < LIMITS.retries) {
        this.retries++;
        throw err;
      }
      throw new ProviderError(err.message, err.status, false, { cause: err });
    }
  }

  /** The same embedder behind its ceiling. Without `retry`, its failures are final. */
  embedder(embedder: Embedder, { retry }: { retry: boolean }): Embedder {
    return {
      model: embedder.model,
      dims: embedder.dims,
      tokenUpperBound: (text) => embedder.tokenUpperBound(text),
      embed: (...args) => this.#attempt("embedding", retry, () => embedder.embed(...args)),
    };
  }

  /** The same model behind its ceilings: token counts share one, whatever they're for. */
  chat(chat: ChatModel, kind: "decision" | "answer", { retry }: { retry: boolean }): ChatModel {
    return {
      ...chat,
      countInputTokens: (request) =>
        this.#attempt("tokenCount", retry, () => chat.countInputTokens(request)),
      generate: (...args) => this.#attempt(kind, retry, () => chat.generate(...args)),
    };
  }
}
