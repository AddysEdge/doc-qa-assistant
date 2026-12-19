import { describe, expect, it } from "vitest";
import { readEvalConfig } from "../../src/lib/eval/eval-config";

const keys = { GEMINI_API_KEY: "gemini-key", ANTHROPIC_API_KEY: "anthropic-key" };

describe("readEvalConfig: the judge's provider and credentials", () => {
  it("keeps the free Gemini judge by default, with Gemini's key", () => {
    expect(readEvalConfig(keys)).toMatchObject({
      judgeProvider: "gemini",
      judgeModel: "gemini-3.6-flash",
      judgeApiKey: "gemini-key",
      judgeThinkingLevel: "medium",
    });
  });

  it("selects an Anthropic judge with Anthropic's key and Sonnet 5.5 by default", () => {
    expect(readEvalConfig({ ...keys, EVAL_JUDGE_PROVIDER: "anthropic" })).toMatchObject({
      judgeProvider: "anthropic",
      judgeModel: "claude-sonnet-5-5",
      judgeApiKey: "anthropic-key",
    });
    // The judge's key never comes from the answer provider's setting.
    expect(
      readEvalConfig({ GEMINI_API_KEY: "gemini-key", EVAL_JUDGE_PROVIDER: "anthropic" })
        .judgeApiKey,
    ).toBe("");
  });

  it("rejects an unknown judge provider", () => {
    expect(() => readEvalConfig({ ...keys, EVAL_JUDGE_PROVIDER: "openai" })).toThrow(
      /EVAL_JUDGE_PROVIDER/,
    );
  });
});
