export interface FusedResult {
  id: string;
  score: number;
  /** 1-based rank in each input list, or null when the id isn't in that list. */
  ranks: (number | null)[];
}

/**
 * Reciprocal rank fusion: each list adds 1 / (k + rank) for every id it contains. Only ranks
 * matter, so a cosine distance and a ts_rank_cd score never have to be put on the same scale.
 */
export function reciprocalRankFusion(lists: readonly (readonly string[])[], k = 60): FusedResult[] {
  const fused = new Map<string, FusedResult>();
  lists.forEach((list, listIndex) => {
    list.forEach((id, position) => {
      let entry = fused.get(id);
      if (!entry) {
        entry = { id, score: 0, ranks: lists.map(() => null) };
        fused.set(id, entry);
      }
      if (entry.ranks[listIndex] !== null) return; // a repeat within one list keeps its best rank
      entry.ranks[listIndex] = position + 1;
      entry.score += 1 / (k + position + 1);
    });
  });
  // Ties break by id, so the same inputs always give the same order.
  return [...fused.values()].sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
}
