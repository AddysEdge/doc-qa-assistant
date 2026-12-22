// What the diagnostics record when a reply is rejected, refused or declined, through the real
// answer path after retrieval (answerFromSources) with a fake model: no database, no network. Every
// reply is synthetic. These pin today's behaviour: a failure is a finding to report, not a reason
// to change the expectation.
import { describe, expect, it } from "vitest";
import { answerFromSources, DECLINED_TEXT } from "../../src/lib/answer/answer";
import { REFUSAL_TEXT } from "../../src/lib/answer/refusal";
import { pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { itemDiagnostics } from "../../src/lib/eval/diagnostics";
import type { ChatResult } from "../../src/lib/llm/chat";
import { source } from "../helpers/eval-outcomes";
import { createFakeChat } from "../helpers/fake-chat";

type Protocol = "markdown-1" | "answer-units-1" | "answer-units-4";

const sources = ["S1", "S2"].map((id) => source(id, `https://example.invalid/${id}`));

/** One question answered with `result` under `protocol`, and the failure codes recorded for it. */
async function ask(protocol: Protocol, result: Partial<ChatResult>) {
  const { chat } = createFakeChat(() => result, { structuredOutput: protocol !== "markdown-1" });
  const outcome = await answerFromSources("Which index types are there?", sources, {
    chat: protocol === "answer-units-4" ? { ...chat, answerProtocol: protocol } : chat,
    priceOf: pricingFor,
    budget: new SpendGuard(1),
    retryBackoffMs: () => 0,
  });
  const { decoderFailures, citationFailures } = itemDiagnostics(outcome, null);
  return { outcome, codes: { decoderFailures, citationFailures } };
}

/** The same two claims in the protocol's own format, citing S1 and `second`. */
const twoClaims = (protocol: Protocol, second: string) =>
  protocol === "markdown-1"
    ? `- B-trees handle ranges [S1].\n- Hash indexes handle equality [${second}].`
    : JSON.stringify({
        kind: "answer",
        units: [
          { sentence: "B-trees handle ranges.", sources: ["S1"] },
          { sentence: "Hash indexes handle equality.", sources: [second] },
        ],
      });

// T11. eval/metrics.ts builds the forged-id rate from check.forgedCount and check.citationCount.
describe("a claim citing a source that wasn't delivered", () => {
  it.each(["answer-units-1", "answer-units-4"] as const)(
    "is caught by the decoder under %s, so the citation check counts no forged id",
    async (protocol) => {
      const { outcome, codes } = await ask(protocol, { text: twoClaims(protocol, "S9") });
      expect(outcome).toMatchObject({
        kind: "refusal",
        text: REFUSAL_TEXT,
        refusalReason: "validation_failed",
        rawText: null,
        structured: { protocol, problems: [{ code: "invalid_source_id", unit: 1, detail: "S9" }] },
        // The check read "", so even the valid [S1] isn't counted.
        check: { ok: false, forgedIds: [], citationCount: 0, forgedCount: 0 },
      });
      expect(codes).toEqual({
        decoderFailures: ["invalid_source_id"],
        citationFailures: ["empty"],
      });
    },
  );

  it("is counted as a forged id under markdown-1, which has no decoder", async () => {
    const text = twoClaims("markdown-1", "S9");
    const { outcome, codes } = await ask("markdown-1", { text });
    expect(outcome).toMatchObject({
      kind: "refusal",
      text: REFUSAL_TEXT,
      refusalReason: "validation_failed",
      rawText: text,
      check: { ok: false, forgedIds: ["S9"], citationCount: 2, forgedCount: 1 },
    });
    expect(outcome.structured).toBeUndefined();
    expect(codes).toEqual({
      decoderFailures: null,
      citationFailures: ["forged_ids", "uncited_sentences"],
    });
  });

  it.each(["markdown-1", "answer-units-1", "answer-units-4"] as const)(
    "is served under %s once it cites a delivered source instead",
    async (protocol) => {
      const { outcome, codes } = await ask(protocol, { text: twoClaims(protocol, "S2") });
      expect(outcome).toMatchObject({
        kind: "answer",
        text: twoClaims("markdown-1", "S2"),
        refusalReason: null,
        check: { ok: true, citedIds: ["S1", "S2"], citationCount: 2, forgedCount: 0 },
      });
      expect(codes).toEqual({
        decoderFailures: protocol === "markdown-1" ? null : [],
        citationFailures: [],
      });
    },
  );
});

// T14. Null means the decoder didn't run; an empty array means it ran and found nothing.
describe("refusals, declines and format failures under answer-units-1", () => {
  const CUT_OFF = '{"kind":"answer","units":[{"sentence":"B-trees';

  it("records no failure for the model's own refusal", async () => {
    const { outcome, codes } = await ask("answer-units-1", {
      text: JSON.stringify({ kind: "refusal", units: [] }),
    });
    expect(outcome).toMatchObject({
      kind: "refusal",
      text: REFUSAL_TEXT,
      refusalReason: "insufficient_evidence",
      check: { ok: true, isRefusal: true },
    });
    expect(codes).toEqual({ decoderFailures: [], citationFailures: [] });
  });

  it("records a decline as not decoded, though the citation check reports empty", async () => {
    const { outcome, codes } = await ask("answer-units-1", {
      text: CUT_OFF,
      stopReason: "refusal",
      refusalCategory: "cyber",
    });
    expect(outcome).toMatchObject({
      kind: "refusal",
      text: DECLINED_TEXT,
      refusalReason: "model_declined",
      refusalCategory: "cyber",
      structured: { providerText: CUT_OFF, problems: [] },
    });
    expect(codes).toEqual({ decoderFailures: null, citationFailures: ["empty"] });
  });

  it("records the same text as malformed JSON when the model didn't decline", async () => {
    const { outcome, codes } = await ask("answer-units-1", { text: CUT_OFF });
    expect(outcome).toMatchObject({
      kind: "refusal",
      text: REFUSAL_TEXT,
      refusalReason: "validation_failed",
      structured: { providerText: CUT_OFF, problems: [{ code: "malformed_json", unit: null }] },
    });
    expect(codes).toEqual({ decoderFailures: ["malformed_json"], citationFailures: ["empty"] });
  });
});
