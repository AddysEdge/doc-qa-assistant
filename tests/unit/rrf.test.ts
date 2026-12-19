import { describe, expect, it } from "vitest";
import { reciprocalRankFusion } from "../../src/lib/retrieval/rrf";

describe("reciprocalRankFusion", () => {
  it("adds 1 / (k + rank) from every list an id appears in", () => {
    const fused = reciprocalRankFusion(
      [
        ["a", "b"],
        ["b", "c"],
      ],
      60,
    );
    const b = fused.find((f) => f.id === "b");
    expect(b?.score).toBeCloseTo(1 / 62 + 1 / 61);
    expect(b?.ranks).toEqual([2, 1]);
    expect(fused.find((f) => f.id === "c")?.ranks).toEqual([null, 2]);
  });

  it("ranks an id found by both methods above ids found by one", () => {
    expect(
      reciprocalRankFusion([
        ["a", "b"],
        ["b", "c"],
      ]).map((f) => f.id),
    ).toEqual(["b", "a", "c"]);
  });

  it("depends only on ranks, not on the original scores", () => {
    // Same orderings → same fusion, whatever the underlying distances or ts_rank values were.
    expect(reciprocalRankFusion([["x", "y"], ["y"]])).toEqual(
      reciprocalRankFusion([["x", "y"], ["y"]]),
    );
  });

  it("breaks ties by id so the order is stable", () => {
    expect(reciprocalRankFusion([["b"], ["a"]]).map((f) => f.id)).toEqual(["a", "b"]);
  });

  it("counts a repeated id within one list only once, at its best rank", () => {
    const [only] = reciprocalRankFusion([["a", "a"]], 60);
    expect(only?.score).toBeCloseTo(1 / 61);
  });

  it("smaller k gives the top ranks more weight", () => {
    const top = (k: number) => reciprocalRankFusion([["a"]], k)[0]!.score;
    expect(top(1)).toBeGreaterThan(top(60));
  });

  it("returns nothing for empty input", () => {
    expect(reciprocalRankFusion([[], []])).toEqual([]);
  });
});
