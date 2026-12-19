import type { JudgeInput } from "./judge";
import type { JudgeVerdict } from "./metrics";

// The judge's schema-enforced response contract (verdict-schema-1, SPEC §5.3). The provider
// constrains the reply to a schema built from the grading input, one required boolean per
// decision; the app then checks the reply against that same contract locally and turns it into
// the indexed verdict every earlier judge produced. Nothing is ever repaired or inferred: a reply
// that isn't exactly the contract is unusable.

/** A key point's field: K0 for key point index 0, and so on. */
export const keyPointField = (index: number) => `K${index}`;
/** A sentence's field: S0 for sentence index 0, and so on. */
export const sentenceField = (index: number) => `S${index}`;

const TOP_FIELDS = ["rubric", "key_points", "sentences"] as const;

/** A closed object of `count` required booleans, named by `field`. */
function decisions(count: number, field: (index: number) => string, description: string) {
  const names = Array.from({ length: count }, (_, i) => field(i));
  return {
    type: "object",
    description,
    properties: Object.fromEntries(names.map((name) => [name, { type: "boolean" }])),
    required: names,
    additionalProperties: false,
  };
}

/**
 * The schema for one grading input. Every object is closed (additionalProperties false), every
 * property is required, and each decision is a named boolean, so the provider's grammar fixes
 * exactly how many decisions there are and what each is called. No array length or string
 * constraint is used: structured outputs don't support them.
 */
export function verdictSchema(
  input: Pick<JudgeInput, "keyPoints" | "sentences">,
  rubricVersion: string,
): Record<string, unknown> {
  return {
    type: "object",
    properties: {
      rubric: { type: "string", const: rubricVersion },
      key_points: decisions(
        input.keyPoints.length,
        keyPointField,
        "One decision per key point: K0 is key point index 0, K1 index 1, and so on. true if the key point is present.",
      ),
      sentences: decisions(
        input.sentences.length,
        sentenceField,
        "One decision per sentence: S0 is sentence index 0, S1 index 1, and so on. true if the sentence is supported.",
      ),
    },
    required: [...TOP_FIELDS],
    additionalProperties: false,
  };
}

const isObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

/** Field names in a problem: JSON-quoted, so a stray space or symbol shows, and kept short. */
const names = (keys: string[]) =>
  keys
    .slice(0, 5)
    .map((k) => JSON.stringify(k.slice(0, 40)))
    .join(", ") + (keys.length > 5 ? `, and ${keys.length - 5} more` : "");

/** Problems with one decision group: exactly `count` booleans named by `field`, nothing else. */
function groupProblems(
  value: unknown,
  group: string,
  count: number,
  field: (index: number) => string,
): string[] {
  if (!isObject(value)) return [`${group} isn't an object`];
  const expected = Array.from({ length: count }, (_, i) => field(i));
  const problems: string[] = [];
  const extra = Object.keys(value).filter((k) => !expected.includes(k));
  const missing = expected.filter((k) => !Object.hasOwn(value, k));
  if (extra.length) problems.push(`${group} has unexpected field(s) ${names(extra)}`);
  if (missing.length) problems.push(`${group} is missing ${names(missing)}`);
  const wrong = expected.filter((k) => Object.hasOwn(value, k) && typeof value[k] !== "boolean");
  if (wrong.length) problems.push(`${group} has non-boolean ${names(wrong)}`);
  return problems;
}

/**
 * Reads a schema-enforced reply. It must be exactly one JSON object of the input's contract, as
 * the reply's only text block: the rubric version, and in each group exactly the named booleans.
 * Prose, a fence, a second object, a truncated object, an extra, missing, misnamed, repeated or
 * escaped field, or a wrong type each make it unusable; the first problems found are returned.
 * Otherwise the decisions become the indexed verdict, K<i> and S<i> at index i.
 */
export function readSchemaVerdict(
  text: string,
  input: Pick<JudgeInput, "keyPoints" | "sentences">,
  rubricVersion: string,
  blocks?: string[],
): JudgeVerdict | string {
  const textBlocks = blocks?.filter((b) => b === "text").length;
  if (textBlocks !== undefined && textBlocks !== 1)
    return `the reply has ${textBlocks} text blocks, not 1`;
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return "not exactly one JSON value (prose, a fence, several objects or a truncated object)";
  }
  if (!isObject(value)) return "not a JSON object";
  const problems: string[] = [];
  const extra = Object.keys(value).filter((k) => !(TOP_FIELDS as readonly string[]).includes(k));
  const missing = TOP_FIELDS.filter((k) => !Object.hasOwn(value, k));
  if (extra.length) problems.push(`unexpected field(s) ${names(extra)}`);
  if (missing.length) problems.push(`missing ${names(missing)}`);
  if (Object.hasOwn(value, "rubric") && value.rubric !== rubricVersion)
    problems.push(
      `rubric is ${JSON.stringify(value.rubric)?.slice(0, 40)}, expected ${rubricVersion}`,
    );
  if (Object.hasOwn(value, "key_points"))
    problems.push(
      ...groupProblems(value.key_points, "key_points", input.keyPoints.length, keyPointField),
    );
  if (Object.hasOwn(value, "sentences"))
    problems.push(
      ...groupProblems(value.sentences, "sentences", input.sentences.length, sentenceField),
    );
  if (problems.length) return problems.join("; ");
  // JSON.parse keeps the last of two equal keys and decodes escapes silently. Every string left
  // is a known field name or the rubric version, none with whitespace, so the reply without its
  // whitespace must be exactly the object written back: otherwise a field was repeated or escaped.
  if (JSON.stringify(value) !== text.replace(/\s+/g, "")) return "a field is repeated or escaped";
  const keyPoints = value.key_points as Record<string, boolean>;
  const sentences = value.sentences as Record<string, boolean>;
  return {
    rubric: rubricVersion,
    key_points: input.keyPoints.map((_, index) => ({
      index,
      present: keyPoints[keyPointField(index)]!,
    })),
    sentences: input.sentences.map((_, index) => ({
      index,
      supported: sentences[sentenceField(index)]!,
    })),
  };
}
