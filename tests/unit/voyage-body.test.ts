// Regression tests from the second M3 hardening review: a Voyage body that stalls after the
// headers must map like any other timeout. The cancellation test pins behavior that must not
// change; the others failed before the fix.
import { describe, expect, it } from "vitest";
import { callWithBudget, SpendGuard } from "../../src/lib/cost/spend-guard";
import {
  ProviderError,
  ProviderResponseError,
  ProviderTimeoutError,
} from "../../src/lib/llm/errors";
import { createVoyageEmbedder } from "../../src/lib/llm/voyage";
import { stalledBody } from "../helpers/stalled-fetch";

describe("Voyage response bodies that stall after the headers", () => {
  const embedder = (fetchFn: typeof fetch) =>
    createVoyageEmbedder({ apiKey: "k", model: "voyage-4", dims: 2, fetchFn, timeoutMs: 50 });

  it.each([200, 503])(
    "maps a stalled %i body to a non-retryable ProviderTimeoutError",
    async (status) => {
      const error = await embedder(stalledBody(status))
        .embed(["t"], "query")
        .catch((e: unknown) => e);
      expect(error).toBeInstanceOf(ProviderTimeoutError);
      expect((error as ProviderTimeoutError).retryable).toBe(false);
    },
    2000,
  );

  it("maps an unreadable success body to a ProviderResponseError, not a raw SyntaxError", async () => {
    const fetchFn = async () => new Response("{not json", { status: 200 });
    const error = await embedder(fetchFn)
      .embed(["t"], "query")
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ProviderResponseError);
    expect((error as ProviderResponseError).retryable).toBe(false);
  });

  it("keeps a caller's cancellation during the body a cancellation", async () => {
    const controller = new AbortController();
    const slow = createVoyageEmbedder({
      apiKey: "k",
      model: "voyage-4",
      dims: 2,
      fetchFn: stalledBody(),
      timeoutMs: 10_000,
    });
    const pending = slow.embed(["t"], "query", { signal: controller.signal });
    setTimeout(() => controller.abort(), 20);
    const error = await pending.catch((e: unknown) => e);
    expect(error).not.toBeInstanceOf(ProviderError);
    expect((error as Error).name).toBe("AbortError");
  }, 2000);

  it("isn't retried, and counts at its full reservation", async () => {
    const fetchFn = stalledBody();
    const guard = new SpendGuard(1);
    await expect(
      callWithBudget(
        guard,
        { label: "embed query", worstCaseUsd: 0.01, backoffMs: () => 0 },
        async () => {
          const r = await embedder(fetchFn).embed(["t"], "query");
          return { value: r, actualUsd: 0 };
        },
      ),
    ).rejects.toBeInstanceOf(ProviderTimeoutError);
    expect(fetchFn).toHaveBeenCalledTimes(1);
    expect(guard.spentUsd).toBeCloseTo(0.01);
  }, 2000);
});
