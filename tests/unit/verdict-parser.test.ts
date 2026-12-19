// The verdict parser policies: strict-1 unchanged, and prose-prefix-1's one fallback (prose,
// then exactly one verdict-shaped JSON object to the end of the reply), with everything else
// still rejected. A policy is recorded with each verdict and isn't part of the judge's id.
import { describe, expect, it } from "vitest";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { pricingFor } from "../../src/lib/cost/pricing";
import {
  CURRENT_PARSER,
  judgeAnswer,
  JudgeError,
  judgeId,
  parserPolicyIdentity,
  parseVerdict,
  parseVerdictUnder,
  PROSE_PREFIX_PARSER,
  RUBRIC_V2,
  STRICT_PARSER,
  type JudgeInput,
} from "../../src/lib/eval/judge";
import { createFakeChat } from "../helpers/fake-chat";

const input: JudgeInput = {
  question: "Q?",
  keyPoints: ["K1", "K2"],
  answer: "- T [S1].",
  sentences: [{ text: "T [S1].", passages: [{ id: "S1", content: "P" }] }],
};
const verdictOf = (over: Record<string, unknown> = {}) =>
  JSON.stringify({
    rubric: "v2",
    key_points: [
      { index: 0, present: true },
      { index: 1, present: false },
    ],
    sentences: [{ index: 0, supported: true }],
    ...over,
  });
const V = verdictOf();
const under = (policy: typeof STRICT_PARSER, text: string) =>
  parseVerdictUnder(policy, text, input, RUBRIC_V2);

describe("the strict path", () => {
  it.each([
    ["bare JSON", V],
    ["JSON with surrounding whitespace", `\n  ${V}  \n`],
    ["a json fence", "```json\n" + V + "\n```"],
    ["a bare fence", "```\n" + V + "\n```"],
  ])("reads %s under both policies, identically", (_, text) => {
    const strict = under(STRICT_PARSER, text);
    const prose = under(PROSE_PREFIX_PARSER, text);
    expect(strict).toMatchObject({ path: "strict" });
    expect(prose).toEqual(strict);
    expect(typeof strict !== "string" && strict.verdict).toEqual(
      parseVerdict(text, input, RUBRIC_V2),
    );
  });
});

describe("the prose-prefix fallback", () => {
  it("reads prose followed, on its own line, by one verdict-shaped object", () => {
    const text = `Looking at the key points first.\n\nThen the sentence.\n${V}\n  \n`;
    expect(under(STRICT_PARSER, text)).toBe("not JSON"); // strict-1 never read these
    const read = under(PROSE_PREFIX_PARSER, text);
    expect(read).toEqual({ verdict: parseVerdict(V, input, RUBRIC_V2), path: "prose-prefix" });
  });

  it("handles braces and escaped quotes inside the object's strings, and quotes in the prose", () => {
    const tricky = verdictOf({
      sentences: [{ index: 0, supported: true, note: 'a } and a { and an escaped \\" quote' }],
    });
    const read = under(PROSE_PREFIX_PARSER, `The "notes" follow.\n${tricky}`);
    expect(read).toMatchObject({ path: "prose-prefix" });
  });

  it.each([
    ["two objects after the prose", `Notes.\n${V}\n${V}`],
    ["a brace in the prose", `Notes {see below}.\n${V}`],
    ["a closing brace in the prose", `Notes } here.\n${V}`],
    ["prose after the object", `Notes.\n${V}\nThat's all.`],
    ["a fence before the object", "Notes.\n```json\n" + V + "\n```"],
    ["a fence after the object", `Notes.\n${V}\n\`\`\``],
    ["a tilde fence in the prose", `Notes ~~~\n${V}`],
    ["the object on the prose's line", `Notes. ${V}`],
    ["an array of objects", `Notes.\n[${V}]`],
    ["a truncated object", `Notes.\n${V.slice(0, -2)}`],
    ["a trailing comma", `Notes.\n${V.slice(0, -1)},}`],
    ["prose only", "Notes, and no verdict."],
  ])("rejects %s", (_, text) => {
    expect(under(PROSE_PREFIX_PARSER, text)).toBe("not JSON");
  });

  it.each([
    ["the wrong rubric", verdictOf({ rubric: "v1" })],
    ["too few key points", verdictOf({ key_points: [{ index: 0, present: true }] })],
    [
      "indexes out of order",
      verdictOf({
        key_points: [
          { index: 1, present: true },
          { index: 0, present: false },
        ],
      }),
    ],
    ["a string for a boolean", verdictOf({ sentences: [{ index: 0, supported: "yes" }] })],
    ["a missing field", JSON.stringify({ rubric: "v2", key_points: [] })],
  ])("still applies every strict check to the object: rejects %s", (_, object) => {
    expect(typeof under(PROSE_PREFIX_PARSER, `Notes.\n${object}`)).toBe("string");
    expect(typeof under(PROSE_PREFIX_PARSER, object)).toBe("string");
  });
});

describe("policy identity and provenance", () => {
  it("fingerprints each policy by its rules and behavior, stably", () => {
    expect(parserPolicyIdentity(STRICT_PARSER)).toBe(parserPolicyIdentity(STRICT_PARSER));
    expect(parserPolicyIdentity(PROSE_PREFIX_PARSER)).not.toBe(parserPolicyIdentity(STRICT_PARSER));
    expect(parserPolicyIdentity({ ...PROSE_PREFIX_PARSER, rules: ["x"] })).not.toBe(
      parserPolicyIdentity(PROSE_PREFIX_PARSER),
    );
    expect(CURRENT_PARSER).toBe(PROSE_PREFIX_PARSER);
  });

  it("records the policy and path with each verdict, and leaves the judge's id alone", async () => {
    const reply = `Grading notes.\n${V}`;
    const chat = createFakeChat(() => ({ text: reply })).chat;
    const deps = { budget: new SpendGuard(1), priceOf: pricingFor };
    const judged = await judgeAnswer(input, {
      ...deps,
      judge: { chat, rubric: RUBRIC_V2, parser: PROSE_PREFIX_PARSER },
    });
    expect(judged.parser).toEqual({
      policy: "prose-prefix-1",
      fingerprint: parserPolicyIdentity(PROSE_PREFIX_PARSER),
      path: "prose-prefix",
    });
    expect(judged.attempts).toBe(1);
    await expect(
      judgeAnswer(input, {
        ...deps,
        budget: new SpendGuard(1),
        judge: { chat, rubric: RUBRIC_V2 },
      }),
    ).rejects.toBeInstanceOf(JudgeError); // strict-1, the default, refuses it twice
    expect(judgeId({ chat, rubric: RUBRIC_V2, parser: PROSE_PREFIX_PARSER })).toBe(
      judgeId({ chat, rubric: RUBRIC_V2 }),
    );
  });

  it("records the strict path for a canonical verdict, under either policy", async () => {
    const chat = createFakeChat(() => ({ text: V })).chat;
    const judged = await judgeAnswer(input, {
      budget: new SpendGuard(1),
      priceOf: pricingFor,
      judge: { chat, rubric: RUBRIC_V2, parser: PROSE_PREFIX_PARSER },
    });
    expect(judged.parser.path).toBe("strict");
    expect(judged.verdict).toEqual(parseVerdict(V, input, RUBRIC_V2));
  });
});
