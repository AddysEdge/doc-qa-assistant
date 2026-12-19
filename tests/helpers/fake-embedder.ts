import type { Embedder } from "../../src/lib/llm/embedder";

/**
 * A free, deterministic stand-in for a real embedder. Each word is hashed into one of `dims`
 * buckets (feature hashing) and the vector is normalized, so texts that share words get similar
 * vectors. That's enough to test the SQL, fusion and caching without an API key.
 * It "bills" one token per character; `usageMultiplier` makes it over-report, to test the guard.
 */
export function createFakeEmbedder(
  model = "fake-hash-v1",
  dims = 1024,
  { usageMultiplier = 1 }: { usageMultiplier?: number } = {},
) {
  const stats = { calls: 0, texts: 0, callTimes: [] as number[], batchChars: [] as number[] };
  const embedder: Embedder = {
    model,
    dims,
    tokenUpperBound: (text) => text.length,
    async embed(texts, _inputType, options) {
      options?.signal?.throwIfAborted(); // like fetch, a cancelled request never goes out
      stats.calls++;
      stats.texts += texts.length;
      stats.callTimes.push(performance.now());
      stats.batchChars.push(texts.reduce((sum, t) => sum + t.length, 0));
      const vectors = texts.map((text) => {
        const v: number[] = Array.from({ length: dims }, () => 0);
        const words = text.toLowerCase().match(/[a-z0-9_]+/g) ?? [];
        for (const word of words) {
          let hash = 2166136261; // FNV-1a
          for (let i = 0; i < word.length; i++)
            hash = Math.imul(hash ^ word.charCodeAt(i), 16777619);
          v[(hash >>> 0) % dims]! += 1;
        }
        if (words.length === 0) v[0] = 1; // cosine distance is undefined for a zero vector
        const norm = Math.hypot(...v);
        return v.map((x) => x / norm);
      });
      const characters = texts.reduce((sum, t) => sum + t.length, 0);
      return { vectors, totalTokens: usageMultiplier * characters };
    },
  };
  return { embedder, stats };
}
