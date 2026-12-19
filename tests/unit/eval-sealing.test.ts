// Blind labels stay blind (SPEC §5.4): per-item judge results of every label candidate are
// withheld from results files from the first judgment, and released only for real tasks whose
// labels are committed for exactly the input shown. Uses scratch git repositories.
import { readFile } from "node:fs/promises";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { AnswerOutcome } from "../../src/lib/answer/answer";
import { appendLabel, savePacket, sealedItems } from "../../src/lib/eval/label-files";
import { buildPacket, type LabelPacket } from "../../src/lib/eval/labels";
import { aggregate, scoreItem, type JudgeVerdict } from "../../src/lib/eval/metrics";
import { markdownSummary, writeResults } from "../../src/lib/eval/report";
import { judgeInputFor, RUBRIC_V1 } from "../../src/lib/eval/judge";
import { makeUnanswerable } from "../helpers/eval-items";
import { outcome, source } from "../helpers/eval-outcomes";
import { factItems, oracleLabel } from "../helpers/eval-validation";
import { scratchRepo } from "../helpers/scratch-repo";

const dev = factItems(20); // the 60 candidates
const items = [...dev, ...factItems(3, "test", 100), makeUnanswerable({ id: "u1", split: "dev" })];
const outcomes = (run: string) =>
  new Map<string, AnswerOutcome>(
    items.map((item, n) => [
      item.id,
      outcome(`${run} says ${item.question.replace("?", "")} [S1].`, [
        source("S1", `u${n}`, `Passage ${n}.`),
        source("S2", `v${n}`, `Other ${n}.`),
      ]),
    ]),
  );
const answers = outcomes("Phase A");
const at = new Date("2026-10-20T00:00:00Z");
const packetFor = (runId: string, o = answers): LabelPacket =>
  buildPacket({ runId, judgeId: "j1", rubric: "v1", items: dev, outcomes: o, at });
const candidates = dev.map((i) => i.id).sort();

/** What a results file shows for each item, written the way npm run eval writes one. */
async function exported(root: string) {
  const sealed = await sealedItems(items, root);
  const yes = (o: AnswerOutcome, id: string): JudgeVerdict => {
    const input = judgeInputFor(
      items.find((i) => i.id === id)!,
      o,
      RUBRIC_V1,
    );
    return {
      rubric: "v1",
      key_points: input.keyPoints.map((_, index) => ({ index, present: true })),
      sentences: input.sentences.map((_, index) => ({ index, supported: true })),
    };
  };
  const scores = items.map((i) => scoreItem(i, answers.get(i.id)!, yes(answers.get(i.id)!, i.id)));
  const aggregates = aggregate(scores);
  const markdown = markdownSummary("run", [{ label: "run 1", aggregates }], null, []);
  const base = await writeResults(
    "baseline-dev",
    { kind: "eval", runs: [{ aggregates, items: scores }] },
    markdown,
    sealed,
    path.join(root, "eval/results"),
  );
  const json = JSON.parse(await readFile(`${base}.json`, "utf8")) as {
    runs: { items: { id: string; correctness: unknown; support: unknown }[] }[];
  };
  const shown = json.runs[0]!.items.filter((s) => s.correctness !== "sealed").map((s) => s.id);
  const withheld = json.runs[0]!.items.filter((s) => s.correctness === "sealed");
  for (const s of withheld) expect(s.support).toBe("sealed");
  const md = await readFile(`${base}.md`, "utf8");
  return { sealed, shown, withheld: withheld.map((s) => s.id).sort(), md };
}

const repos: ReturnType<typeof scratchRepo>[] = [];
const repo = () => {
  const r = scratchRepo();
  repos.push(r);
  return r;
};
afterEach(() => {
  for (const r of repos.splice(0)) r.remove();
});

describe("sealed per-item judge results", { timeout: 60_000 }, () => {
  it("withholds every candidate before any packet exists", async () => {
    const { root } = repo();
    const out = await exported(root);
    expect(out.withheld).toEqual(candidates);
    // Test items and unanswerable items are never label candidates.
    expect(out.shown.sort()).toEqual([
      "test-100",
      "test-101",
      "test-102",
      "test-103",
      "test-104",
      "test-105",
      "test-106",
      "test-107",
      "test-108",
      "u1",
    ]);
    for (const id of candidates) expect(out.md).not.toContain(id);
  });

  it("keeps them sealed after preparation, with partial labels, and with uncommitted labels", async () => {
    const r = repo();
    const packet = packetFor("run-a");
    await savePacket(packet, r.root);
    r.commit("packet");
    expect((await exported(r.root)).withheld).toEqual(candidates);

    for (const t of packet.tasks.slice(0, 20)) await appendLabel(1, oracleLabel(t), r.root);
    r.commit("partial labels");
    expect((await exported(r.root)).withheld).toEqual(candidates);

    for (const t of packet.tasks.slice(20)) await appendLabel(1, oracleLabel(t), r.root);
    expect((await exported(r.root)).withheld).toEqual(candidates); // complete, not committed
  });

  it("keeps them sealed when the committed labels are for different inputs with the same task ids", async () => {
    const r = repo();
    const packet = packetFor("run-a");
    await savePacket(packet, r.root);
    // Labels made for another packet: same ids t01..t37, other answers.
    const other = packetFor("run-a", outcomes("Another run"));
    expect(other.tasks.map((t) => t.id)).toEqual(packet.tasks.map((t) => t.id));
    for (const t of other.tasks) await appendLabel(1, oracleLabel(t), r.root);
    r.commit("labels for other inputs");
    expect((await exported(r.root)).withheld).toEqual(candidates);
  });

  it("releases only the real tasks once every label is committed for its exact input", async () => {
    const r = repo();
    const packet = packetFor("run-a");
    await savePacket(packet, r.root);
    for (const t of packet.tasks) await appendLabel(1, oracleLabel(t), r.root);
    r.commit("round 1 labeled");
    const out = await exported(r.root);
    const real = packet.tasks.filter((t) => !t.calibration).map((t) => t.itemId);
    expect(real).toHaveLength(25);
    expect(out.withheld).toEqual(candidates.filter((id) => !real.includes(id)));
    expect(out.shown).toEqual(expect.arrayContaining(real));
    // Calibration items stay sealed: their own answers were never labeled.
    for (const t of packet.tasks.filter((t) => t.calibration))
      expect(out.withheld).toContain(t.itemId);
  });
});
