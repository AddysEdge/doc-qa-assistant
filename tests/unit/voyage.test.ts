import { describe, expect, it, vi } from "vitest";
import { callWithBudget, SpendGuard } from "../../src/lib/cost/spend-guard";
import { ProviderError } from "../../src/lib/llm/embedder";
import { countTokens } from "gpt-tokenizer/encoding/o200k_base";
import { createVoyageEmbedder, voyageTokenUpperBound } from "../../src/lib/llm/voyage";
import { fixturePage } from "../helpers/fixtures";

function fakeFetch(status: number, body: unknown) {
  return vi.fn<typeof fetch>(async () => new Response(JSON.stringify(body), { status }));
}

const ok = {
  data: [
    { embedding: [0, 1], index: 1 },
    { embedding: [1, 0], index: 0 },
  ],
  model: "voyage-4",
  usage: { total_tokens: 12 },
};

describe("createVoyageEmbedder", () => {
  it("sends the model, input type and dimension, and returns vectors in input order", async () => {
    const fetchFn = fakeFetch(200, ok);
    const embedder = createVoyageEmbedder({
      apiKey: "test-key",
      model: "voyage-4",
      dims: 2,
      fetchFn,
    });
    const result = await embedder.embed(["first", "second"], "document");

    expect(result).toEqual({
      vectors: [
        [1, 0],
        [0, 1],
      ],
      totalTokens: 12,
    });
    const [url, init] = fetchFn.mock.calls[0]!;
    expect(url).toBe("https://api.voyageai.com/v1/embeddings");
    expect(JSON.parse(init?.body as string)).toEqual({
      input: ["first", "second"],
      model: "voyage-4",
      input_type: "document",
      output_dimension: 2,
      truncation: false,
    });
    expect((init?.headers as Record<string, string>).Authorization).toBe("Bearer test-key");
  });

  it.each([
    [429, true],
    [503, true],
    [400, false],
    [401, false],
  ])("turns HTTP %i into a ProviderError (retryable: %s)", async (status, retryable) => {
    const embedder = createVoyageEmbedder({
      apiKey: "k",
      model: "voyage-4",
      dims: 2,
      fetchFn: fakeFetch(status, { detail: "x" }),
    });
    const error = await embedder.embed(["t"], "query").catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ProviderError);
    expect((error as ProviderError).retryable).toBe(retryable);
  });

  it("treats a network failure as retryable", async () => {
    const fetchFn = vi.fn<typeof fetch>(async () => {
      throw new TypeError("fetch failed");
    });
    const embedder = createVoyageEmbedder({ apiKey: "k", model: "voyage-4", dims: 2, fetchFn });
    await expect(embedder.embed(["t"], "query")).rejects.toMatchObject({ retryable: true });
  });

  it("rejects vectors of the wrong size", async () => {
    const embedder = createVoyageEmbedder({
      apiKey: "k",
      model: "voyage-4",
      dims: 3,
      fetchFn: fakeFetch(200, ok),
    });
    await expect(embedder.embed(["a", "b"], "document")).rejects.toThrow(
      /2-dim vector, expected 3/,
    );
  });

  it("rejects a response with the wrong number of vectors", async () => {
    const embedder = createVoyageEmbedder({
      apiKey: "k",
      model: "voyage-4",
      dims: 2,
      fetchFn: fakeFetch(200, ok),
    });
    await expect(embedder.embed(["only one"], "document")).rejects.toThrow(/2 vectors for 1 texts/);
  });
});

describe("voyageTokenUpperBound", () => {
  const overhead = voyageTokenUpperBound("");

  it("is the text's UTF-8 byte length plus a fixed overhead", () => {
    expect(voyageTokenUpperBound("abc") - overhead).toBe(3);
    expect(voyageTokenUpperBound("é") - overhead).toBe(2); // 2 bytes in UTF-8
  });

  it("measures the text after NFC normalization, which can make it longer", () => {
    // U+0958 is excluded from composition: NFC turns it into two code points, 6 bytes in total.
    expect(voyageTokenUpperBound("क़") - overhead).toBe(6);
  });

  it("covers the longest input_type prompt plus special tokens", () => {
    expect(overhead).toBe(
      new TextEncoder().encode("Represent the query for retrieving supporting documents: ").length +
        8,
    );
  });

  it("is at least the o200k count for real docs text", () => {
    const text = fixturePage("sql-createindex.html").html.replace(/<[^>]+>/g, " ");
    expect(voyageTokenUpperBound(text)).toBeGreaterThan(countTokens(text));
  });
});

describe("usage validation", () => {
  it.each([{ total_tokens: -1 }, { total_tokens: 1.5 }, {}])(
    "rejects invalid usage %j",
    async (usage) => {
      const embedder = createVoyageEmbedder({
        apiKey: "k",
        model: "voyage-4",
        dims: 2,
        fetchFn: fakeFetch(200, { ...ok, usage }),
      });
      await expect(embedder.embed(["a", "b"], "document")).rejects.toThrow(/invalid usage/);
    },
  );
});

describe("cancellation before the Voyage call", () => {
  it("sends nothing and settles the reservation at $0", async () => {
    // Cancelled after the budget reserved but before fetch, as during an embedding-cache lookup.
    const fetchFn = fakeFetch(200, ok);
    const embedder = createVoyageEmbedder({ apiKey: "k", model: "voyage-4", dims: 2, fetchFn });
    const guard = new SpendGuard(1);
    const controller = new AbortController();
    const error = await callWithBudget(
      guard,
      { label: "query embedding", worstCaseUsd: 0.01, signal: controller.signal },
      async () => {
        controller.abort();
        const r = await embedder.embed(["query"], "query", { signal: controller.signal });
        return { value: r, actualUsd: 0 };
      },
    ).catch((e: unknown) => e);
    expect((error as Error).name).toBe("AbortError");
    expect(fetchFn).not.toHaveBeenCalled();
    expect(guard.spentUsd).toBe(0);
    expect(guard.reservedUsd).toBe(0);
  });
});
