// A round's parser-policy amendment: bound to its unchanged packet and judge, required before a
// prose-prefix verdict can count, recorded in the agreement and checked by every later step.
import { readFile, writeFile } from "node:fs/promises";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { AnswerOutcome } from "../../src/lib/answer/answer";
import { assertJudgingAllowed } from "../../src/lib/eval/guards";
import {
  judgeId,
  parserPolicyIdentity,
  PROSE_PREFIX_PARSER,
  RUBRIC_V2,
  STRICT_PARSER,
  type Judge,
  type VerdictParse,
} from "../../src/lib/eval/judge";
import {
  appendLabel,
  fileSha256,
  roundPaths,
  savePacket,
  sealedItems,
} from "../../src/lib/eval/label-files";
import { buildPacket, type LabelPacket } from "../../src/lib/eval/labels";
import type { EvalStore } from "../../src/lib/eval/store";
import {
  parseAccepted,
  roundParserPolicy,
  validatedJudge,
  verifyAgreement,
  writeAgreement,
  writeParserAmendment,
} from "../../src/lib/eval/validation";
import { outcome, source } from "../helpers/eval-outcomes";
import { factItems, oracleLabel, truthOf } from "../helpers/eval-validation";
import { createFakeChat } from "../helpers/fake-chat";
import { scratchRepo } from "../helpers/scratch-repo";

let repo: ReturnType<typeof scratchRepo>;
const judge: Judge = { chat: createFakeChat(() => ({})).chat, rubric: RUBRIC_V2 };
const items = factItems(20);
const outcomes = new Map<string, AnswerOutcome>(
  items.map((item, n) => [
    item.id,
    outcome(`- It says ${item.question.replace("?", "")} [S1].`, [
      source("S1", `u${n}`, `Passage ${n}.`),
      source("S2", `v${n}`, `Other ${n}.`),
    ]),
  ]),
);
const PROSE: VerdictParse = {
  policy: "prose-prefix-1",
  fingerprint: parserPolicyIdentity(PROSE_PREFIX_PARSER),
  path: "prose-prefix",
};

/** Round 1 with committed oracle labels, and a store whose verdicts follow the oracle. */
async function round(parseOf: (taskIndex: number) => VerdictParse | undefined) {
  const packet = buildPacket({
    runId: "baseline",
    judgeId: judgeId(judge),
    rubric: "v2",
    context: "answer",
    items,
    outcomes,
    at: new Date("2026-10-25T00:00:00Z"),
  });
  await savePacket(packet, repo.root);
  for (const t of packet.tasks) await appendLabel(1, oracleLabel(t), repo.root);
  repo.commit("round 1 packet and labels");
  const store = {
    async judgmentFor(_run: string, _item: string, _judge: string, inputHash: string) {
      const i = packet.tasks.findIndex((t) => t.inputHash === inputHash);
      const truth = truthOf(packet.tasks[i]!.input);
      const parser = parseOf(i);
      return {
        status: "done",
        inputHash,
        verdict: {
          rubric: "v2",
          key_points: truth.present.map((present, index) => ({ index, present })),
          sentences: truth.supported.map((supported, index) => ({ index, supported })),
        },
        ...(parser && { parser }),
      };
    },
  } as unknown as EvalStore;
  return { packet, store };
}

const amend = () =>
  writeParserAmendment(1, PROSE_PREFIX_PARSER, {
    reason: "test",
    authorizedOn: "2026-10-25",
    root: repo.root,
  });

beforeEach(() => {
  repo = scratchRepo();
});
afterEach(() => repo.remove());

describe("parseAccepted", () => {
  it("counts strict-path verdicts under every policy, and prose-prefix ones only under theirs", () => {
    const strictPath: VerdictParse = { ...PROSE, path: "strict" };
    expect(parseAccepted("strict-1", undefined)).toBe(true); // every record before policies
    expect(parseAccepted("strict-1", strictPath)).toBe(true);
    expect(parseAccepted("strict-1", PROSE)).toBe(false);
    expect(parseAccepted("prose-prefix-1", undefined)).toBe(true);
    expect(parseAccepted("prose-prefix-1", PROSE)).toBe(true);
    expect(parseAccepted("prose-prefix-1", { ...PROSE, fingerprint: "changed" })).toBe(false);
  });
});

describe("a round's parser-policy amendment", { timeout: 60_000 }, () => {
  it("binds the packet as it is and its judge, and leaves the packet's bytes alone", async () => {
    const { packet } = await round(() => undefined);
    const before = await readFile(roundPaths(1, repo.root).packet, "utf8");
    const amendment = await amend();
    expect(amendment).toMatchObject({
      round: 1,
      packetSha256: await fileSha256(roundPaths(1, repo.root).packet),
      judgeId: packet.judgeId,
      rubric: "v2",
      from: "strict-1",
      policy: { id: "prose-prefix-1", fingerprint: parserPolicyIdentity(PROSE_PREFIX_PARSER) },
    });
    expect(await readFile(roundPaths(1, repo.root).packet, "utf8")).toBe(before);
    expect(await roundParserPolicy(1, repo.root)).toMatchObject({
      id: "prose-prefix-1",
      problems: [],
    });
    await expect(amend()).rejects.toThrow(/already exists/);
  });

  it("is refused for strict-1, and once the agreement exists", async () => {
    const { store } = await round(() => undefined);
    await expect(
      writeParserAmendment(1, STRICT_PARSER, { reason: "", authorizedOn: "", root: repo.root }),
    ).rejects.toThrow(/strict-1 needs no amendment/);
    await writeAgreement(1, { root: repo.root, store });
    await expect(amend()).rejects.toThrow(/agreement exists/);
  });

  it("is distrusted once the packet changes", async () => {
    await round(() => undefined);
    await amend();
    const file = roundPaths(1, repo.root).packet;
    const packet = JSON.parse(await readFile(file, "utf8")) as LabelPacket;
    await writeFile(file, JSON.stringify({ ...packet, createdAt: "x" }, null, 2) + "\n");
    expect((await roundParserPolicy(1, repo.root)).problems).toContain(
      "the parser amendment names another packet",
    );
  });

  it("leaves sealing as it was", async () => {
    await round(() => undefined);
    const sealed = await sealedItems(items, repo.root);
    await amend();
    expect(await sealedItems(items, repo.root)).toEqual(sealed);
  });
});

describe("agreement under a parser policy", { timeout: 60_000 }, () => {
  it("refuses a prose-prefix verdict in a round without the amendment", async () => {
    const { store } = await round((i) => (i === 0 ? PROSE : undefined));
    await expect(writeAgreement(1, { root: repo.root, store })).rejects.toThrow(
      /1 task\(s\) have verdicts read under another parser policy than round 1's \(strict-1\)/,
    );
  });

  it("records the amended policy, verifies it, and hands it to the validated judge", async () => {
    // Earlier verdicts carry no parse record (strict-1), one names the strict path, two the fallback.
    const { store } = await round((i) =>
      i < 2 ? PROSE : i === 2 ? { ...PROSE, path: "strict" } : undefined,
    );
    await amend();
    repo.commit("parser amendment");
    const record = await writeAgreement(1, { root: repo.root, store });
    repo.commit("round 1 agreement");
    expect(record.schema).toBe(3); // with the round's judge transitions: none here
    expect(record.judgeTransitions).toEqual([]);
    expect(record.parserPolicy).toEqual({
      id: "prose-prefix-1",
      fingerprint: parserPolicyIdentity(PROSE_PREFIX_PARSER),
      amendmentSha256: await fileSha256(roundPaths(1, repo.root).parserPolicy),
    });
    expect(record.verdicts.slice(0, 4).map((v) => v.parse)).toEqual([
      "prose-prefix",
      "prose-prefix",
      "strict",
      "strict",
    ]);
    expect((await verifyAgreement(1, repo.root)).problems).toEqual([]);
    expect(await validatedJudge(repo.root)).toMatchObject({
      judgeId: judgeId(judge),
      parserPolicy: "prose-prefix-1",
      reason: null,
    });
  });

  it("notices an amendment changed after the agreement", async () => {
    const { store } = await round(() => undefined);
    await amend();
    repo.commit("parser amendment");
    await writeAgreement(1, { root: repo.root, store });
    repo.commit("round 1 agreement");
    const file = roundPaths(1, repo.root).parserPolicy;
    const amendment = JSON.parse(await readFile(file, "utf8"));
    await writeFile(file, JSON.stringify({ ...amendment, reason: "edited" }, null, 2) + "\n");
    const { problems } = await verifyAgreement(1, repo.root);
    expect(problems).toContain("round 1's parser policy changed after the agreement");
    expect(problems.some((p) => p.startsWith("commit ") && p.includes("parser-policy.json"))).toBe(
      true,
    );
  });
});

describe("judging under the validated judge", () => {
  it("refuses a judge whose parser policy isn't the validated one", () => {
    const validated = {
      judgeId: "j",
      rubric: "v2",
      parserPolicy: "prose-prefix-1" as const,
      parserFingerprint: parserPolicyIdentity(PROSE_PREFIX_PARSER),
      round: 1,
      agreementSha256: "a",
      reason: null,
    };
    const run = {
      subset: "smoke",
      config: "baseline",
      repetitions: [1, 2, 3],
      judging: true,
      devOnly: true,
      includesTest: false,
      final: false,
    };
    expect(() =>
      assertJudgingAllowed({ ...run, judgeId: "j", parserPolicy: "strict-1", validated }),
    ).toThrow(/parser policy \(strict-1\) isn't the validated one \(prose-prefix-1/);
    expect(() =>
      assertJudgingAllowed({ ...run, judgeId: "j", parserPolicy: "prose-prefix-1", validated }),
    ).not.toThrow();
  });
});
