import { describe, expect, it } from "vitest";
import type { AnswerOutcome } from "../../src/lib/answer/answer";
import {
  answerProtocolFor,
  decodeAnswer,
  sentencePolicyFor,
  UNITS2_PROTOCOL,
  UNITS_PROTOCOL,
  MARKDOWN_PROTOCOL,
} from "../../src/lib/answer/protocol";
import {
  checkCitations,
  splitSentences,
  type SentencePolicy,
} from "../../src/lib/citations/validate";
import { readAppConfig, ConfigError } from "../../src/lib/config";
import type { EvalItem } from "../../src/lib/eval/dataset";
import { promptIdentity, protocolIdentity } from "../../src/lib/eval/identity";
import { judgeInputFor, judgeInputHash } from "../../src/lib/eval/judge";

const v1 = (text: string) => splitSentences(text, "sentences-1");
const v2 = (text: string) => splitSentences(text, "sentences-2");
const both = (text: string) => ({ v1: v1(text).length, v2: v2(text).length });

describe("the sentences-2 candidate policy", () => {
  it("keeps a bare SQL placeholder ellipsis inside one sentence", () => {
    const identity =
      "An identity column is created with GENERATED ... AS IDENTITY in CREATE TABLE.";
    expect(v1(identity)).toEqual([
      "An identity column is created with GENERATED ...",
      "AS IDENTITY in CREATE TABLE.",
    ]);
    expect(v2(identity)).toEqual([identity]);
    expect(both("Every role can read it through the GRANT ... TO PUBLIC form.")).toEqual({
      v1: 2,
      v2: 1,
    });
    expect(both("Write it as GENERATED... AS IDENTITY without a space.")).toEqual({ v1: 2, v2: 1 });
  });

  it("treats a backticked or single-character ellipsis as both policies always did", () => {
    expect(both("Use `GENERATED ... AS IDENTITY` in CREATE TABLE.")).toEqual({ v1: 1, v2: 1 });
    expect(both("Use GRANT … TO PUBLIC for every role.")).toEqual({ v1: 1, v2: 1 });
  });

  it("still ends a sentence at an ordinary prose ellipsis", () => {
    expect(both("It waited... Then it failed.")).toEqual({ v1: 2, v2: 2 });
    expect(both("The docs say ... AS noted above, it fails.")).toEqual({ v1: 2, v2: 2 });
    expect(both("WAIT... STOP before it fails.")).toEqual({ v1: 2, v2: 2 });
    expect(both("grant ... to public lets every role read it.")).toEqual({ v1: 2, v2: 2 });
    expect(both("Use GRANT .... TO PUBLIC here.")).toEqual({ v1: 2, v2: 2 });
  });

  it("leaves abbreviations and quotations as they were, apart from a quoted placeholder", () => {
    expect(both("Use an index, e.g. a B-tree, for ranges.")).toEqual({ v1: 1, v2: 1 });
    expect(both('He wrote "Done." Then he left.')).toEqual({ v1: 2, v2: 2 });
    expect(both('The docs call it "GRANT ... TO PUBLIC" in the example.')).toEqual({
      v1: 2,
      v2: 1,
    });
  });

  it("still splits off a real second sentence after a placeholder", () => {
    expect(v2("Use GRANT ... TO PUBLIC. Every role can then read it.")).toEqual([
      "Use GRANT ... TO PUBLIC.",
      "Every role can then read it.",
    ]);
    expect(v2("Run SELECT ... FROM a. Then run DELETE ... WHERE b.")).toEqual([
      "Run SELECT ... FROM a.",
      "Then run DELETE ... WHERE b.",
    ]);
    expect(v2("Use GRANT ... TO PUBLIC... Passwords leak.")).toHaveLength(2);
  });

  it("splits exactly as sentences-1 wherever there's no placeholder", () => {
    const samples = [
      "One. Two! Three? Four.",
      "Use it [S1]. Then this [S2]. And `SET x = 1. Then RESET x` stays.",
      "Values (e.g. 1, 2) work. So do others (i.e. 3).",
      'She said "stop." He stopped.',
      "Ends with an ellipsis...",
      "",
    ];
    for (const text of samples) expect(v2(text)).toEqual(v1(text));
  });
});

const ids = ["S1", "S2"];
const reply = (sentences: { sentence: string; sources: string[] }[]) =>
  JSON.stringify({ kind: "answer", units: sentences });

describe("the unit check under each protocol", () => {
  const placeholder = {
    sentence: "An identity column is created with GENERATED ... AS IDENTITY in CREATE TABLE.",
    sources: ["S1"],
  };

  it("accepts a placeholder unit only under answer-units-2", () => {
    const old = decodeAnswer(reply([placeholder]), ids, UNITS_PROTOCOL.sentencePolicy);
    expect(old).toMatchObject({ ok: false, problems: [{ code: "multiple_sentences", unit: 0 }] });
    const candidate = decodeAnswer(reply([placeholder]), ids, UNITS2_PROTOCOL.sentencePolicy);
    expect(candidate.ok).toBe(true);
    // The rendering passes the citation check under the same policy, every sentence cited.
    const text = candidate.ok ? candidate.text : "";
    expect(checkCitations(text, ids, "sentences-2")).toMatchObject({ ok: true, sentenceCount: 1 });
    // Read under sentences-1, the same rendering would leave its first piece uncited: the
    // policy has to be the same everywhere an answer is split.
    expect(checkCitations(text, ids, "sentences-1").failures).toContain("uncited_sentences");
  });

  it("still rejects a genuine two-sentence unit and every other unit problem", () => {
    const twoSentences = {
      sentence: "Use GRANT ... TO PUBLIC. Passwords are stored in plain text.",
      sources: ["S1"],
    };
    const policy: SentencePolicy = "sentences-2";
    expect(decodeAnswer(reply([twoSentences]), ids, policy)).toMatchObject({
      ok: false,
      problems: [{ code: "multiple_sentences" }],
    });
    expect(decodeAnswer(reply([{ ...placeholder, sources: ["S9"] }]), ids, policy)).toMatchObject({
      ok: false,
      problems: [{ code: "invalid_source_id" }],
    });
    expect(decodeAnswer(reply([{ ...placeholder, sources: [] }]), ids, policy)).toMatchObject({
      ok: false,
      problems: [{ code: "missing_sources" }],
    });
    expect(
      decodeAnswer(
        reply([{ ...placeholder, sentence: `${placeholder.sentence} [S1]` }]),
        ids,
        policy,
      ),
    ).toMatchObject({ ok: false, problems: [{ code: "embedded_citation" }] });
  });

  it("can't hide an uncited claim behind a placeholder", () => {
    const text =
      "Use GRANT ... TO PUBLIC to let every role read it [S1]. Superusers bypass all checks.";
    expect(checkCitations(text, ids, "sentences-2")).toMatchObject({
      ok: false,
      uncitedSentences: ["Superusers bypass all checks."],
    });
    // "KEYWORD ... KEYWORD" joins pieces into one sentence, which still needs a valid citation.
    const joined = "Use GRANT ... TO PUBLIC... DROP every table on the server.";
    expect(checkCitations(joined, ids, "sentences-2")).toMatchObject({
      ok: false,
      sentenceCount: 1,
      failures: ["uncited_sentences"],
    });
    expect(checkCitations("Use GRANT ... TO PUBLIC [S7].", ids, "sentences-2").failures).toContain(
      "forged_ids",
    );
  });
});

describe("versioning", () => {
  it("leaves answer-units-1's fingerprint, and the recorded run identities, unchanged", () => {
    // The fingerprint every committed answer-units-1 run recorded (e.g. vector-only repetition 4).
    expect(protocolIdentity(UNITS_PROTOCOL)).toBe(
      "e3141ed249b51b208f419e1cb8a86197b4ea44fd22f3e396b0101485f7fff3d5",
    );
    expect(protocolIdentity(MARKDOWN_PROTOCOL)).toBeNull();
  });

  it("gives answer-units-2 its own fingerprint over the same prompt", () => {
    expect(protocolIdentity(UNITS2_PROTOCOL)).not.toBe(protocolIdentity(UNITS_PROTOCOL));
    expect(promptIdentity(UNITS2_PROTOCOL)).toBe(promptIdentity(UNITS_PROTOCOL));
  });

  it("uses the candidate only when a structured chat model opts in", () => {
    expect(answerProtocolFor({ structuredOutput: true })).toBe(UNITS_PROTOCOL);
    expect(answerProtocolFor({ structuredOutput: true, answerProtocol: "answer-units-2" })).toBe(
      UNITS2_PROTOCOL,
    );
    expect(answerProtocolFor({ answerProtocol: "answer-units-2" })).toBe(MARKDOWN_PROTOCOL);
  });

  it("reads every stored outcome under the policy it was produced with", () => {
    expect(sentencePolicyFor(undefined)).toBe("sentences-1");
    expect(sentencePolicyFor("markdown-1")).toBe("sentences-1");
    expect(sentencePolicyFor("answer-units-1")).toBe("sentences-1");
    expect(sentencePolicyFor("answer-units-2")).toBe("sentences-2");
  });

  it("builds an answer-units-1 judge input exactly as before, and a candidate's under its policy", () => {
    const item = { question: "How do I add an identity column?", expected_key_points: ["k"] };
    const text = "An identity column uses GENERATED ... AS IDENTITY in CREATE TABLE [S1].";
    const outcome = (protocol?: string) =>
      ({
        text,
        sources: [{ id: "S1", content: "Identity columns." }],
        ...(protocol && { structured: { protocol, providerText: "", problems: [] } }),
      }) as unknown as AnswerOutcome;
    const rubric = { context: "sentences" } as const;
    const old = judgeInputFor(item as EvalItem, outcome("answer-units-1"), rubric);
    expect(old.sentences.map((s) => s.passages.length)).toEqual([0, 1]);
    // Same input, and so the same hash, as an outcome with no protocol recorded at all.
    expect(judgeInputHash(old)).toBe(
      judgeInputHash(judgeInputFor(item as EvalItem, outcome(), rubric)),
    );
    const candidate = judgeInputFor(item as EvalItem, outcome("answer-units-2"), rubric);
    expect(candidate.sentences).toHaveLength(1);
    expect(candidate.sentences[0]!.passages).toHaveLength(1);
    expect(judgeInputHash(candidate)).not.toBe(judgeInputHash(old));
  });
});

describe("ANSWER_PROTOCOL", () => {
  const env = {
    DATABASE_URL: "postgres://x",
    VOYAGE_API_KEY: "v",
    EMBED_MODEL: "voyage-4",
    ANSWER_PROVIDER: "anthropic",
    ANTHROPIC_API_KEY: "a",
    ANSWER_BUDGET_NAME: "claude-trial",
  };

  it("defaults to answer-units-1 and takes answer-units-2 only for Anthropic", () => {
    expect(readAppConfig(env).answerProtocol).toBe("answer-units-1");
    expect(readAppConfig({ ...env, ANSWER_PROTOCOL: "answer-units-2" }).answerProtocol).toBe(
      "answer-units-2",
    );
    expect(() => readAppConfig({ ...env, ANSWER_PROTOCOL: "answer-units-9" })).toThrow(ConfigError);
    expect(() =>
      readAppConfig({
        ...env,
        ANSWER_PROVIDER: "gemini",
        GEMINI_API_KEY: "g",
        ANSWER_BUDGET_NAME: "m3-dev",
        ANSWER_PROTOCOL: "answer-units-2",
      }),
    ).toThrow(/needs structured output/);
  });
});
