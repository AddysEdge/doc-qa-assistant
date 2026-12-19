// Identities across the protocol change: every earlier run's identity is unchanged, and the
// structured protocol's prompt, schema and rendering are each part of its fingerprint.
import { describe, expect, it } from "vitest";
import {
  ANSWER_UNITS_SCHEMA,
  MARKDOWN_PROTOCOL,
  UNITS_PROTOCOL,
  type AnswerProtocol,
} from "../../src/lib/answer/protocol";
import { buildLock } from "../../src/lib/eval/dataset";
import { executionIdentity, compatibilityProblems } from "../../src/lib/eval/selection";
import {
  promptIdentity,
  protocolIdentity,
  runIdentity,
  type CorpusIdentity,
} from "../../src/lib/eval/identity";
import { createFakeChat } from "../helpers/fake-chat";
import { makeItem } from "../helpers/eval-items";

// The prompt identity the Haiku baseline (51b2c4f9…) and the Sonnet diagnostic recorded.
const RECORDED_PROMPT = "9a42c46d410a847b4a03f95c030b0da20ade7ffb281848a83607ae093ff8fdf8";

const identityFor = (structuredOutput: boolean) =>
  runIdentity({
    lock: buildLock([makeItem({ id: "a", split: "dev" })], ["a"], "s", new Date(0), []),
    fixtures: [],
    corpus: {
      name: "main",
      chunks: 1,
      embedding: ["voyage-4/1024"],
      digest: "d",
    } as CorpusIdentity,
    queryEmbedder: { model: "voyage-4", dims: 1024 },
    config: { name: "baseline", corpus: "main", k: 8, mode: "hybrid", candidates: 40, rrfK: 60 },
    answerModel: createFakeChat(() => ({}), { structuredOutput }).chat,
    repetition: 1,
  });

describe("identities", () => {
  it("leave the markdown protocol's prompt identity as every earlier run recorded it", () => {
    expect(promptIdentity()).toBe(RECORDED_PROMPT);
    expect(promptIdentity(MARKDOWN_PROTOCOL)).toBe(RECORDED_PROMPT);
    expect(protocolIdentity(MARKDOWN_PROTOCOL)).toBeNull();
  });

  it("give a markdown run exactly the fields it had, so its run id is unchanged", () => {
    const identity = identityFor(false);
    expect(Object.keys(identity).sort()).toEqual(
      [
        "kind",
        "dataset",
        "fixtures",
        "corpus",
        "queryEmbedder",
        "config",
        "prompt",
        "answerModel",
        "repetition",
      ].sort(),
    );
    expect(identity.prompt).toBe(RECORDED_PROMPT);
  });

  it("give a structured run its own prompt and a protocol fingerprint", () => {
    const identity = identityFor(true);
    expect(identity.prompt).toBe(promptIdentity(UNITS_PROTOCOL));
    expect(identity.prompt).not.toBe(RECORDED_PROMPT);
    expect(identity.protocol).toBe(protocolIdentity(UNITS_PROTOCOL));
    expect(identity.protocol).toMatch(/^[0-9a-f]{64}$/);
  });

  it("change the fingerprint when the prompt, the schema or the protocol changes", () => {
    const base = protocolIdentity(UNITS_PROTOCOL);
    const variants: AnswerProtocol[] = [
      { ...UNITS_PROTOCOL, system: `${UNITS_PROTOCOL.system}\n7. Be brief.` },
      { ...UNITS_PROTOCOL, schema: { ...ANSWER_UNITS_SCHEMA, description: "x" } },
      { ...UNITS_PROTOCOL, id: "markdown-1" },
    ];
    for (const v of variants) expect(protocolIdentity(v)).not.toBe(base);
  });

  it("keep a structured run from being compared with a markdown baseline", () => {
    const problems = compatibilityProblems(
      executionIdentity(identityFor(false)),
      executionIdentity(identityFor(true)),
    );
    expect(problems).toEqual([
      "its prompt differs from the baseline's",
      "its protocol differs from the baseline's",
    ]);
    expect(
      compatibilityProblems(
        executionIdentity(identityFor(true)),
        executionIdentity(identityFor(true)),
      ),
    ).toEqual([]);
  });
});
