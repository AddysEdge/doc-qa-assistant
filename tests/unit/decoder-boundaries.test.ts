// Where the local checks reject replies the provider's schema allows, and where answer-units-1 and
// answer-units-4 decide differently on purpose. Every reply is synthetic. These pin today's
// behaviour: a failure is a finding to report, not a reason to change the expectation.
import { describe, expect, it } from "vitest";
import {
  ANSWER_UNITS_SCHEMA,
  decodeAnswer,
  UNITS4_PROTOCOL,
  UNITS_PROTOCOL,
  type AnswerProtocol,
  type FormatProblemCode,
} from "../../src/lib/answer/protocol";
import { REFUSAL_TEXT } from "../../src/lib/answer/refusal";
import { tokenizeInline } from "../../src/lib/citations/markdown";

const answer = (...units: unknown[]) => ({ kind: "answer", units });
const oneUnit = (sentence: string) => answer({ sentence, sources: ["S1"] });

/** The rendered text of an accepted reply, or the problem codes of a rejected one. */
function verdict(protocol: AnswerProtocol, reply: unknown): string | FormatProblemCode[] {
  const decoded = decodeAnswer(JSON.stringify(reply), ["S1"], protocol);
  return decoded.ok ? decoded.text : decoded.problems.map((p) => p.code);
}

// T8. The whole schema, so a new constraint (minItems on units, minLength on sql, or a rule tying
// kind to units) fails here: the replies rejected below would then no longer be schema-legal.
describe("what the provider's schema allows", () => {
  it("allows a refusal with units, an answer without any, and empty SQL", () => {
    const description: unknown = expect.any(String);
    expect(ANSWER_UNITS_SCHEMA).toEqual({
      type: "object",
      properties: {
        kind: { type: "string", enum: ["answer", "refusal"], description },
        units: {
          type: "array",
          description,
          items: {
            type: "object",
            properties: {
              sentence: { type: "string", description },
              sources: { type: "array", minItems: 1, items: { type: "string" }, description },
              sql: { type: "string", description },
            },
            required: ["sentence", "sources"],
            additionalProperties: false,
          },
        },
      },
      required: ["kind", "units"],
      additionalProperties: false,
    });
  });
});

describe.each([UNITS_PROTOCOL, UNITS4_PROTOCOL])("shared checks under $id", (protocol) => {
  // T8.
  it.each<[string, unknown, FormatProblemCode]>([
    ["a refusal with a unit", { ...oneUnit("Run this:"), kind: "refusal" }, "refusal_with_units"],
    ["an answer with no units", answer(), "empty_answer"],
    ["empty SQL", answer({ sentence: "Run this:", sources: ["S1"], sql: "" }), "unsafe_sql"],
  ])("rejects a schema-legal reply: %s", (_, reply, code) => {
    expect(verdict(protocol, reply)).toEqual([code]);
  });

  it.each<[string, unknown, string]>([
    ["a refusal with no units", { kind: "refusal", units: [] }, REFUSAL_TEXT],
    [
      "an answer with SQL",
      answer({ sentence: "Run this:", sources: ["S1"], sql: "SELECT 1;" }),
      "- Run this [S1]:\n\n```\nSELECT 1;\n```",
    ],
    ["an answer that leaves SQL out", oneUnit("Run this:"), "- Run this [S1]:"],
  ])("accepts %s", (_, reply, text) => {
    expect(verdict(protocol, reply)).toBe(text);
  });

  // T7. Each of these is one sentence to a reader, but sentences-1 ends it at the "?" or "etc.)".
  it.each([
    "GIN indexes on jsonb support ?, ?| and ?&, plus the jsonpath operators @? and @@.",
    'The "?" operator tests whether a key exists.',
    "Index types (B-tree, hash, etc.) suit different queries.",
  ])("reads one sentence as two: %s", (sentence) => {
    expect(verdict(protocol, oneUnit(sentence))).toEqual(["multiple_sentences"]);
  });

  it("reports a bare operator list as a rendering fault, though the split causes it", () => {
    // The second piece, "?| ?&.", has no words, so the unit check counts one sentence. Rendering
    // then puts [S1] in that wordless piece, and the rest no longer cites anything.
    const reply = oneUnit("The jsonb key operators are ? ?| ?&.");
    expect(verdict(protocol, reply)).toEqual(["render_mismatch"]);
  });

  it.each([
    [
      "The jsonb `?` operator tests whether a key exists.",
      "- The jsonb `?` operator tests whether a key exists [S1].",
    ],
    [
      "The jsonb operators ?, ?| and ?& test for keys.",
      "- The jsonb operators ?, ?| and ?& test for keys [S1].",
    ],
    [
      "Index types such as B-tree, hash, etc. suit different queries.",
      "- Index types such as B-tree, hash, etc. suit different queries [S1].",
    ],
    // Accepted, but the operator is taken for final punctuation and ends up after the citation.
    [
      "Test whether a key exists with the operator ?.",
      "- Test whether a key exists with the operator [S1]?.",
    ],
  ])("accepts one sentence: %s", (sentence, text) => {
    expect(verdict(protocol, oneUnit(sentence))).toBe(text);
  });
});

// T4 and T5. answer-units-4 adds its inline-code rule on purpose; these differences aren't defects.
describe("where answer-units-4 is stricter than answer-units-1", () => {
  it.each<[string, string, FormatProblemCode]>([
    [
      "Use GRANT … TO PUBLIC for every role.",
      "- Use GRANT … TO PUBLIC for every role [S1].",
      "unmarked_ellipsis",
    ],
    [
      "The fallback is NULL...DO NOT assume a timeout.",
      "- The fallback is NULL...DO NOT assume a timeout [S1].",
      "unmarked_ellipsis",
    ],
    ["The build continues...", "- The build continues [S1]...", "unmarked_ellipsis"],
    [
      "Use `CREATE INDEX to add one.",
      "- Use `CREATE INDEX to add one [S1].",
      "malformed_inline_code",
    ],
    [
      "Use ``CREATE INDEX`` to add one.",
      "- Use ``CREATE INDEX`` to add one [S1].",
      "malformed_inline_code",
    ],
  ])("only answer-units-4 rejects: %s", (sentence, text, code) => {
    expect(verdict(UNITS_PROTOCOL, oneUnit(sentence))).toBe(text);
    expect(verdict(UNITS4_PROTOCOL, oneUnit(sentence))).toEqual([code]);
  });

  it.each([
    [
      "Use `GRANT ... TO PUBLIC` for every role.",
      "- Use `GRANT ... TO PUBLIC` for every role [S1].",
    ],
    ["Use `CREATE INDEX` to add one.", "- Use `CREATE INDEX` to add one [S1]."],
    ["Use \\`CREATE INDEX\\` to add one.", "- Use \\`CREATE INDEX\\` to add one [S1]."],
  ])("both accept: %s", (sentence, text) => {
    expect(verdict(UNITS_PROTOCOL, oneUnit(sentence))).toBe(text);
    expect(verdict(UNITS4_PROTOCOL, oneUnit(sentence))).toBe(text);
  });

  it("reads escaped backticks as a code span: a backslash means nothing to the tokenizer", () => {
    expect(tokenizeInline("Use \\`CREATE INDEX\\` to add one.")).toEqual([
      { kind: "text", text: "Use \\" },
      { kind: "code", text: "CREATE INDEX\\" },
      { kind: "text", text: " to add one." },
    ]);
  });
});
