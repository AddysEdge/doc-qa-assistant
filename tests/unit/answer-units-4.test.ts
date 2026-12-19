import { describe, expect, it } from "vitest";
import {
  answerProtocolFor,
  decodeAnswer,
  sentencePolicyFor,
  UNITS4_PROTOCOL,
  UNITS_PROTOCOL,
} from "../../src/lib/answer/protocol";
import { checkCitations } from "../../src/lib/citations/validate";
import { readAppConfig } from "../../src/lib/config";
import { buildLock } from "../../src/lib/eval/dataset";
import { CONFIGS } from "../../src/lib/eval/experiments";
import {
  identityHash,
  promptIdentity,
  protocolIdentity,
  runIdentity,
} from "../../src/lib/eval/identity";
import { judgeInputFor, judgeInputHash, RUBRIC_V1, RUBRIC_V2 } from "../../src/lib/eval/judge";
import { createChatModel } from "../../src/lib/llm/create-chat";
import { makeItem } from "../helpers/eval-items";
import { outcome, source } from "../helpers/eval-outcomes";
import { createFakeChat } from "../helpers/fake-chat";

const ids = ["S1", "S2"];
const item = makeItem({ id: "synthetic-identity" });
const identityFixture = {
  lock: buildLock([item], [item.id], "identity", new Date("2026-12-18T00:00:00Z"), []),
  fixtures: [],
  corpus: { name: "main", chunks: 1, embedding: ["fake/2"], digest: "synthetic-corpus" },
  queryEmbedder: { model: "fake", dims: 2 },
  config: CONFIGS["vector-only"]!,
  repetition: 1,
};

const unit = (sentence: string, sources = ["S1"]) => ({ sentence, sources });
const decode = (...units: ReturnType<typeof unit>[]) =>
  decodeAnswer(JSON.stringify({ kind: "answer", units }), ids, UNITS4_PROTOCOL);

describe("answer-units-4 formatting", () => {
  it.each([
    "GENERATED ... AS IDENTITY",
    "GRANT ... TO PUBLIC",
    "ALTER TABLE ... DETACH PARTITION",
    "ALTER TABLE … DETACH PARTITION",
  ])("preserves a marked SQL synopsis: %s", (sql) => {
    expect(decode(unit(`Use \`${sql}\`.`))).toMatchObject({
      ok: true,
      text: `- Use \`${sql}\` [S1].`,
    });
  });

  it("keeps the optional complete SQL statement under its cited unit", () => {
    const sql = "CREATE INDEX i ON t (c);";
    const reply = JSON.stringify({
      kind: "answer",
      units: [{ ...unit("Create the index."), sql }],
    });
    expect(decodeAnswer(reply, ids, UNITS4_PROTOCOL)).toMatchObject({
      ok: true,
      text: `- Create the index [S1].\n\n\`\`\`\n${sql}\n\`\`\``,
    });
  });

  it.each([
    "The fallback is NULL ... DO NOT assume a timeout.",
    "The fallback is NULL...DO NOT assume a timeout.",
    "The fallback is NULL…DO NOT assume a timeout.",
    "The fallback is NULL .... DO NOT assume a timeout.",
    "Use GENERATED ... AS IDENTITY.",
    "Use `GENERATED` ... `AS IDENTITY`.",
  ])("rejects unmarked ellipses: %s", (sentence) => {
    expect(decode(unit(sentence))).toMatchObject({
      ok: false,
      problems: [{ code: "unmarked_ellipsis", unit: 0 }],
    });
  });

  it.each([
    "Use `GENERATED ... AS IDENTITY.",
    "Use GENERATED ... AS IDENTITY`.",
    "Use ``GENERATED ... AS IDENTITY``.",
  ])("rejects malformed inline code: %s", (sentence) => {
    expect(decode(unit(sentence))).toMatchObject({
      ok: false,
      problems: [{ code: "malformed_inline_code", unit: 0 }],
    });
  });

  it("preserves the prose sentence boundary and each unit's actual sources", () => {
    const first = "Use `ALTER TABLE ... DETACH PARTITION`.";
    const second = "Then inspect the partition.";
    expect(decode(unit(`${first} ${second}`))).toMatchObject({
      ok: false,
      problems: [{ code: "multiple_sentences", unit: 0 }],
    });
    expect(decode(unit(first), unit(second, []))).toMatchObject({
      ok: false,
      problems: [{ code: "missing_sources", unit: 1 }],
    });

    const decoded = decode(unit(first), unit(second, ["S2"]));
    if (!decoded.ok) throw new Error("Expected two sourced units");
    const lines = [
      "Use `ALTER TABLE ... DETACH PARTITION` [S1].",
      "Then inspect the partition [S2].",
    ];
    expect(decoded.text).toBe(lines.map((line) => `- ${line}`).join("\n"));
    expect(checkCitations(decoded.text, ids, UNITS4_PROTOCOL.sentencePolicy)).toMatchObject({
      ok: true,
      sentenceCount: 2,
      citedIds: ids,
    });
    const sources = ids.map((id) => source(id, `https://example.invalid/${id}`));
    const served = outcome(decoded.text, sources, {
      structured: { protocol: UNITS4_PROTOCOL.id, providerText: "", problems: [] },
    });
    expect(judgeInputFor(item, served, RUBRIC_V1).sentences).toEqual(
      lines.map((text, i) => ({
        text,
        passages: [{ id: ids[i], content: sources[i]!.content }],
      })),
    );
  });

  it("enforces the schema, valid source IDs and citation placement with marked SQL", () => {
    const sql = "Use `GENERATED ... AS IDENTITY`.";
    const reply = JSON.stringify({ kind: "answer", units: [{ sentence: sql }] });
    expect(decodeAnswer(reply, ids, UNITS4_PROTOCOL)).toMatchObject({
      ok: false,
      problems: [{ code: "unexpected_shape" }],
    });
    expect(decode(unit(sql, ["S9"]))).toMatchObject({
      ok: false,
      problems: [{ code: "invalid_source_id" }],
    });
    expect(decode(unit("Use `GENERATED ... AS IDENTITY [S1]`.", []))).toMatchObject({
      ok: false,
      problems: [{ code: "missing_sources" }],
    });
    expect(decode(unit("Use `GENERATED ... AS IDENTITY` [S1]."))).toMatchObject({
      ok: false,
      problems: [{ code: "embedded_citation" }],
    });
  });
});

describe("answer-units-4 selection and identity", () => {
  it("uses the configured Anthropic opt-in and refuses incompatible configurations", () => {
    const env = {
      DATABASE_URL: "postgres://example.invalid/test",
      VOYAGE_API_KEY: "fake",
      EMBED_MODEL: "voyage-4",
      ANSWER_PROVIDER: "anthropic",
      ANTHROPIC_API_KEY: "fake",
      GEMINI_API_KEY: "fake",
      ANSWER_BUDGET_NAME: "synthetic",
    };
    expect(answerProtocolFor(createChatModel(readAppConfig(env)))).toBe(UNITS_PROTOCOL);
    const optedIn = { ...env, ANSWER_PROTOCOL: "answer-units-4" };
    const config = readAppConfig(optedIn);
    expect(answerProtocolFor(createChatModel(config))).toBe(UNITS4_PROTOCOL);
    expect(() => readAppConfig({ ...optedIn, ANSWER_PROVIDER: "gemini" })).toThrow(
      "ANSWER_PROTOCOL=answer-units-4 needs structured output",
    );
    expect(() => createChatModel({ ...config, answerProvider: "gemini" })).toThrow(
      "ANSWER_PROTOCOL=answer-units-4 needs structured output",
    );
    expect(() => answerProtocolFor({ answerProtocol: "answer-units-4" })).toThrow(
      "answer-units-4 requires structured output",
    );
    expect(sentencePolicyFor("answer-units-4")).toBe("sentences-1");
  });

  it("binds the separate prompt and unit validation contract to the new identity", () => {
    const { chat } = createFakeChat(() => ({}), { structuredOutput: true });
    const old = runIdentity({ ...identityFixture, answerModel: chat });
    const current = runIdentity({
      ...identityFixture,
      answerModel: { ...chat, answerProtocol: "answer-units-4" },
    });
    expect(current.prompt).toBe(promptIdentity(UNITS4_PROTOCOL));
    expect(current.prompt).not.toBe(old.prompt);
    expect(current.protocol).toBe(
      "0c8773e1b9b8d1bee3db2987a2c8a1e64ca6fd2207b7ddcaa72ef991f14aaff7",
    );
    expect(current.protocol).toBe(protocolIdentity(UNITS4_PROTOCOL));
    expect(identityHash(current)).not.toBe(identityHash(old));
  });

  // Digests of the synthetic run identity and both rubrics' input hashes measured at a246979.
  it.each([
    ["markdown-1", false, "9906813d8c703edf85b9ee38c8be3b64835036d68a738476487383c5ba16abd4"],
    [
      "answer-units-1",
      undefined,
      "8eec66318889cafc3f0400a63fcc90b16bb283f178711d93b49d830ddceb9921",
    ],
    [
      "answer-units-2",
      "answer-units-2",
      "bf5ca699af2a48c79a46b97bfb2ce5bdf4ad7d149c708f7a6ffe187107fd5164",
    ],
    [
      "answer-units-3",
      "answer-units-3",
      "dd94fd70f3b5564828a05a935988d6d393a9b8473a0a549c14288d29b9e078ed",
    ],
    [
      "answer-units-3-control-1",
      "answer-units-3-control-1",
      "a6b478c31034c798a8fec38f397f6d56cc567aa84920d20b176684243fd152ca",
    ],
  ] as const)(
    "preserves %s's execution identity and judge inputs",
    (id, answerProtocol, digest) => {
      const { chat } = createFakeChat(() => ({}), { structuredOutput: answerProtocol !== false });
      const answerModel = answerProtocol ? { ...chat, answerProtocol } : chat;
      const protocol = answerProtocolFor(answerModel);
      expect(protocol.id).toBe(id);
      const run = runIdentity({ ...identityFixture, answerModel });
      const sources = [source("S1", "https://example.invalid", "Synthetic passage.")];
      const judgeInputs = [
        "The fallback is NULL ... DO NOT assume a timeout [S1].",
        "Use GRANT ... TO PUBLIC [S1].",
        "Detach it with ALTER TABLE ... DETACH PARTITION [S1].",
        "Use `GENERATED ... AS IDENTITY` [S1]. Then check the column [S1].",
      ].flatMap((text) => {
        const saved = outcome(text, sources, {
          text,
          ...(protocol.schema && {
            structured: { protocol: protocol.id, providerText: "", problems: [] },
          }),
        });
        return [RUBRIC_V1, RUBRIC_V2].map((rubric) =>
          judgeInputHash(judgeInputFor(item, saved, rubric)),
        );
      });
      expect(identityHash({ run, judgeInputs })).toBe(digest);
    },
  );
});
