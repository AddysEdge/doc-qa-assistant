import { describe, expect, it } from "vitest";
import { canonicalJson, sha256 } from "../../src/lib/eval/dataset";
import { repetitionsFor } from "../../src/lib/eval/repetitions";

describe("which repetitions an eval invocation runs", () => {
  it("runs 1..N for --runs N, as before", () => {
    expect(repetitionsFor({ runs: "1", final: false })).toEqual([1]);
    expect(repetitionsFor({ runs: "3", final: false })).toEqual([1, 2, 3]);
  });

  it("refuses a run count that isn't a whole number of 1 or more", () => {
    for (const runs of ["0", "-1", "2.5", "x"])
      expect(() => repetitionsFor({ runs, final: false })).toThrow("--runs must be 1 or more");
  });

  it("runs one unused repetition alone for --repetition N", () => {
    expect(repetitionsFor({ runs: "1", repetition: "4", final: false })).toEqual([4]);
  });

  it("names several repetitions, once each and in order, to assemble them into one file", () => {
    expect(repetitionsFor({ runs: "1", repetition: "5,6,7", final: false })).toEqual([5, 6, 7]);
    for (const repetition of ["7,6", "5,5", "5,,6", "5,x"])
      expect(() => repetitionsFor({ runs: "1", repetition, final: false })).toThrow(/--repetition/);
  });

  it("refuses --repetition with --runs, with --final, or when it isn't a whole number", () => {
    expect(() => repetitionsFor({ runs: "3", repetition: "4", final: false })).toThrow("not both");
    expect(() => repetitionsFor({ runs: "1", repetition: "4", final: true })).toThrow(
      "drop --repetition",
    );
    for (const repetition of ["0", "1.5", "four"])
      expect(() => repetitionsFor({ runs: "1", repetition, final: false })).toThrow(
        "--repetition must be a whole number",
      );
  });

  it("gives a repetition its own run id and leaves the others' unchanged", () => {
    // Run ids hash the identity, and repetitions differ only in their number (identity.ts).
    const id = (repetition: number) => sha256(canonicalJson({ kind: "answers", repetition }));
    const before = [1, 2, 3].map(id);
    expect(repetitionsFor({ runs: "3", final: false }).map(id)).toEqual(before);
    expect(before).not.toContain(
      id(repetitionsFor({ runs: "1", repetition: "4", final: false })[0]!),
    );
  });
});
