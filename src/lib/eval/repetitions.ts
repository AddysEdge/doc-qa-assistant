/**
 * Which repetitions one eval invocation runs. `--runs N` runs 1..N, the noise plan's repetitions.
 * `--repetition N` runs that one repetition alone: a fresh measurement under a run identity no
 * earlier run used, such as the local M5 check of a config whose repetition 1 is already stored.
 * `--repetition 5,6,7` names several, in increasing order: it assembles repetitions measured one
 * at a time (each with its own cap) into one results file, which is what a baseline is read from.
 * Runs 1..N keep their identities, since repetitions differ only in their number. It isn't for the
 * final evaluation, whose single attempt has an identity of its own.
 */
export function repetitionsFor(opts: {
  runs: string;
  repetition?: string;
  final: boolean;
}): number[] {
  if (opts.repetition !== undefined) {
    const list = opts.repetition.split(",").map(Number);
    if (list.some((n) => !Number.isInteger(n) || n < 1))
      throw new Error("--repetition must be a whole number, 1 or more");
    if (list.some((n, i) => i > 0 && n <= list[i - 1]!))
      throw new Error("--repetition lists repetitions once each, in increasing order");
    if (opts.runs !== "1") throw new Error("Use --runs or --repetition, not both.");
    if (opts.final) throw new Error("The final evaluation is one attempt: drop --repetition.");
    return list;
  }
  const runs = Number(opts.runs);
  if (!Number.isInteger(runs) || runs < 1) throw new Error("--runs must be 1 or more");
  return Array.from({ length: runs }, (_, i) => i + 1);
}
