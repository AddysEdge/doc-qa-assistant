/** Must match `vector(1024)` in db/migrations/0002_chunks.sql. */
export const EMBEDDING_DIMS = 1024;

export type EmbedInputType = "query" | "document";

export interface EmbedResult {
  /** One vector per input text, in input order. */
  vectors: number[][];
  /** Tokens the provider says it used (this is what it bills). */
  totalTokens: number;
}

export interface Embedder {
  readonly model: string;
  readonly dims: number;
  /**
   * A guaranteed upper bound on the tokens the provider can bill for one text. The spend guard
   * reserves this amount, so it must never be lower than the real count.
   */
  tokenUpperBound(text: string): number;
  /** Aborting `signal` cancels the request; the caller must still count it as possibly billed. */
  embed(
    texts: string[],
    inputType: EmbedInputType,
    options?: { signal?: AbortSignal },
  ): Promise<EmbedResult>;
}

export { ProviderError } from "./errors";
