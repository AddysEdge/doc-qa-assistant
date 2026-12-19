/** The one refusal sentence. The model must output exactly this when the sources don't answer. */
export const REFUSAL_TEXT = "I can't find this in the PostgreSQL docs.";

/** Exact match after trimming whitespace, nothing looser. */
export function isRefusal(text: string): boolean {
  return text.trim() === REFUSAL_TEXT;
}
