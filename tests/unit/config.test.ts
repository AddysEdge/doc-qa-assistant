import { describe, expect, it } from "vitest";
import {
  ConfigError,
  FREE_TIER_BUDGETS,
  paidBudgetProblem,
  readAppConfig,
} from "../../src/lib/config";

const complete = {
  DATABASE_URL: "postgres://x",
  VOYAGE_API_KEY: "v",
  EMBED_MODEL: "voyage-4",
  GEMINI_API_KEY: "g",
  ANSWER_BUDGET_NAME: "m3-dev",
};
// Anthropic bills every call, so its config names an approved paid budget row.
const anthropic = {
  ...complete,
  ANSWER_PROVIDER: "anthropic",
  ANTHROPIC_API_KEY: "a",
  ANSWER_BUDGET_NAME: "claude-trial",
};

describe("readAppConfig", () => {
  it("applies the documented Gemini defaults", () => {
    expect(readAppConfig(complete)).toMatchObject({
      answerProvider: "gemini",
      answerApiKey: "g",
      answerModel: "gemini-3.8-flash",
      fallbackModel: null,
      effort: "low",
      maxTokens: 8192,
      requestCapUsd: 0.6,
      k: 8,
      retrievalMode: "hybrid",
    });
  });

  it("refuses a retrieval mode the app doesn't serve", () => {
    expect(() => readAppConfig({ ...complete, RETRIEVAL_MODE: "fts" })).toThrow(
      /RETRIEVAL_MODE must be hybrid or vector/,
    );
  });

  it("applies the documented Anthropic defaults", () => {
    expect(readAppConfig(anthropic)).toMatchObject({
      answerProvider: "anthropic",
      answerApiKey: "a",
      answerModel: "claude-opus-5-5",
      fallbackModel: "claude-opus-4-8",
      effort: "medium",
      maxTokens: 4000,
    });
  });

  it("lists every missing setting at once, without echoing any values", () => {
    const error = (() => {
      try {
        readAppConfig({ VOYAGE_API_KEY: "secret-value" });
      } catch (e) {
        return e as Error;
      }
    })();
    expect(error).toBeInstanceOf(ConfigError);
    expect(error?.message).toMatch(/DATABASE_URL.*GEMINI_API_KEY.*ANSWER_BUDGET_NAME/);
    expect(error?.message).not.toContain("secret-value");
  });

  it("treats Anthropic as paid and refuses the free-tier budget rows, whatever GEMINI_TIER says", () => {
    expect(readAppConfig(anthropic)).toMatchObject({ billing: "paid" });
    expect(readAppConfig(complete)).toMatchObject({ billing: "free" });
    for (const budget of FREE_TIER_BUDGETS) {
      for (const tier of [undefined, "free"]) {
        expect(() =>
          readAppConfig({ ...anthropic, ANSWER_BUDGET_NAME: budget, GEMINI_TIER: tier }),
        ).toThrow(/tracks free-tier usage only/);
      }
    }
  });

  it("turns the refusal fallback on by default only for Opus 5.5, and never for Haiku", () => {
    const haiku = { ...anthropic, ANSWER_MODEL: "claude-haiku-5-5" };
    expect(readAppConfig(haiku).fallbackModel).toBeNull();
    expect(readAppConfig({ ...haiku, ANSWER_FALLBACK_MODEL: "none" }).fallbackModel).toBeNull();
    expect(() => readAppConfig({ ...haiku, ANSWER_FALLBACK_MODEL: "claude-opus-4-8" })).toThrow(
      /ANSWER_FALLBACK_MODEL/,
    );
    expect(readAppConfig(anthropic).fallbackModel).toBe("claude-opus-4-8"); // Opus 5.5 unchanged
  });

  it("asks for the key of the chosen provider only", () => {
    expect(() => readAppConfig({ ...complete, ANSWER_PROVIDER: "anthropic" })).toThrow(
      /ANTHROPIC_API_KEY/,
    );
    expect(() => readAppConfig({ ...complete, ANSWER_PROVIDER: "openai" })).toThrow(
      /ANSWER_PROVIDER/,
    );
  });

  it("turns the fallback off with 'none' and rejects bad numbers and efforts", () => {
    expect(readAppConfig({ ...anthropic, ANSWER_FALLBACK_MODEL: "none" }).fallbackModel).toBeNull();
    expect(() => readAppConfig({ ...complete, ANSWER_EFFORT: "extreme" })).toThrow(/ANSWER_EFFORT/);
    expect(() => readAppConfig({ ...complete, ANSWER_MAX_TOKENS: "10" })).toThrow(
      /ANSWER_MAX_TOKENS/,
    );
  });

  it("rejects settings Gemini doesn't support", () => {
    expect(() => readAppConfig({ ...complete, ANSWER_EFFORT: "max" })).toThrow(
      /ANSWER_EFFORT must be one of low, medium, high/,
    );
    expect(() => readAppConfig({ ...complete, ANSWER_FALLBACK_MODEL: "gemini-3.8-flash" })).toThrow(
      /ANSWER_FALLBACK_MODEL/,
    );
  });

  it("leaves the deployed demo's limits off unless they're set", () => {
    expect(readAppConfig(complete)).toMatchObject({ dailyCapUsd: null, rateLimit: null });
  });

  it("reads the daily cap and the per-IP limit, keyed on the named proxy header", () => {
    const deployed = {
      ...complete,
      DAILY_CAP_USD: "0.25",
      RATE_LIMIT_PER_MINUTE: "3",
      RATE_LIMIT_PER_DAY: "10",
      CLIENT_IP_HEADER: "X-Client-IP",
    };
    expect(readAppConfig(deployed)).toMatchObject({
      dailyCapUsd: 0.25,
      rateLimit: { perMinute: 3, perDay: 10, clientIpHeader: "x-client-ip" },
    });
  });

  it("refuses a rate limit without the header it's keyed on, and bad limit values", () => {
    expect(() => readAppConfig({ ...complete, RATE_LIMIT_PER_DAY: "10" })).toThrow(
      /CLIENT_IP_HEADER/,
    );
    const header = { ...complete, CLIENT_IP_HEADER: "x-client-ip" };
    expect(() => readAppConfig({ ...header, RATE_LIMIT_PER_MINUTE: "2.5" })).toThrow(
      /RATE_LIMIT_PER_MINUTE must be a whole number/,
    );
    expect(() => readAppConfig({ ...header, RATE_LIMIT_PER_MINUTE: "0" })).toThrow(
      /RATE_LIMIT_PER_MINUTE/,
    );
    expect(() => readAppConfig({ ...complete, DAILY_CAP_USD: "-1" })).toThrow(/DAILY_CAP_USD/);
  });

  it("defaults to Gemini's free tier and takes paid only as an explicit choice", () => {
    const paid = { ...complete, GEMINI_TIER: "paid", ANSWER_BUDGET_NAME: "paid-trial" };
    expect(readAppConfig(complete).geminiTier).toBe("free");
    expect(readAppConfig(paid).geminiTier).toBe("paid");
    expect(() => readAppConfig({ ...complete, GEMINI_TIER: "pro" })).toThrow(/GEMINI_TIER/);
    expect(() => readAppConfig({ ...anthropic, GEMINI_TIER: "paid" })).toThrow(
      /GEMINI_TIER=paid only applies with ANSWER_PROVIDER=gemini/,
    );
  });

  it("never lets paid calls spend against a ledger row that tracks free-tier usage", () => {
    for (const budget of FREE_TIER_BUDGETS) {
      expect(() =>
        readAppConfig({ ...complete, GEMINI_TIER: "paid", ANSWER_BUDGET_NAME: budget }),
      ).toThrow(/tracks free-tier usage only/);
      expect(paidBudgetProblem(budget, "free")).toBeNull();
      expect(paidBudgetProblem(budget, "paid")).toMatch(/own approved budget row/);
    }
    expect(FREE_TIER_BUDGETS).toEqual(["m3-dev", "m4-dev"]);
    expect(paidBudgetProblem("paid-trial", "paid")).toBeNull();
  });
});
