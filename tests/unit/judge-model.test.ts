// The judge's model is built for its own provider with that provider's key, through the real
// adapters on a fake fetch: nothing leaves the process.
import type { Pool } from "pg";
import { describe, expect, it, vi } from "vitest";
import { ConfigError } from "../../src/lib/config";
import { readEvalConfig } from "../../src/lib/eval/eval-config";
import { createJudgeChat, judgeBillingTier } from "../../src/lib/eval/judge-model";

const keys = { GEMINI_API_KEY: "gemini-key", ANTHROPIC_API_KEY: "anthropic-key" };
const pool = {} as Pool; // never queried: the calls below don't touch a quota
const request = { system: "rubric", userMessage: "<question>Q?</question>" };

function capture(response: () => Response) {
  return vi.fn<typeof fetch>(async () => response());
}

describe("createJudgeChat", () => {
  it("builds a Sonnet 5.5 judge on Anthropic's key, with no fallback and no sampling settings", async () => {
    const config = readEvalConfig({ ...keys, EVAL_JUDGE_PROVIDER: "anthropic" });
    const fetchFn = capture(() => Response.json({ input_tokens: 42 }));
    const judge = createJudgeChat(config, { geminiTier: "free", timeoutMs: 5000, pool, fetchFn });
    expect(judge.preflight).toBeUndefined(); // no Gemini quota in front of it
    expect(judge.settings).toMatchObject({
      model: "claude-sonnet-5-5",
      max_tokens: 8192,
      output_config: { effort: "medium" },
    });
    expect(judge.settings).not.toHaveProperty("fallbacks");
    expect(await judge.countInputTokens(request)).toBe(42);
    const [url, init] = fetchFn.mock.calls[0]!;
    expect(String(url)).toContain("/v1/messages/count_tokens");
    expect(new Headers(init!.headers).get("x-api-key")).toBe("anthropic-key");
    expect(JSON.parse(init!.body as string)).toMatchObject({ model: "claude-sonnet-5-5" });
    expect(judgeBillingTier(config, "free")).toBe("paid");
  });

  it("keeps the Gemini judge on Gemini's key, in JSON mode, behind its quota", async () => {
    const config = readEvalConfig(keys);
    const fetchFn = capture(() => Response.json({ totalTokens: 7 }));
    const judge = createJudgeChat(config, { geminiTier: "free", timeoutMs: 5000, pool, fetchFn });
    expect(judge.settings).toMatchObject({
      generationConfig: { responseMimeType: "application/json" },
    });
    expect(await judge.countInputTokens(request)).toBe(7);
    const [url, init] = fetchFn.mock.calls[0]!;
    expect(String(url)).toContain("gemini-3.6-flash:countTokens");
    expect(new Headers(init!.headers).get("x-goog-api-key")).toBe("gemini-key");
    expect(judgeBillingTier(config, "free")).toBe("free");
    // On the paid tier its limits are unverified, so it sends nothing at all.
    const paid = createJudgeChat(config, { geminiTier: "paid", timeoutMs: 5000, pool, fetchFn });
    expect(() => paid.preflight!("count")).toThrow(/paid-tier limits/);
  });

  it("names the judge provider's missing key instead of borrowing the answer provider's", () => {
    const config = readEvalConfig({
      GEMINI_API_KEY: "gemini-key",
      EVAL_JUDGE_PROVIDER: "anthropic",
    });
    expect(() => createJudgeChat(config, { geminiTier: "free", timeoutMs: 5000, pool })).toThrow(
      ConfigError,
    );
    expect(() => createJudgeChat(config, { geminiTier: "free", timeoutMs: 5000, pool })).toThrow(
      /ANTHROPIC_API_KEY is not set/,
    );
  });
});
