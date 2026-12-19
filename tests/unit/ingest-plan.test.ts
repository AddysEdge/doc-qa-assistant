import { describe, expect, it } from "vitest";
import {
  batchChunks,
  planEmbeddings,
  prepareChunks,
  type PreparedChunk,
} from "../../src/lib/ingest/ingest";
import { fixturePage } from "../helpers/fixtures";

const { page, html } = fixturePage("indexes-types.html");
const chunks = prepareChunks(page, html);
const config = { model: "voyage-4", dims: 1024, inputType: "document" };
const storedFor = (overrides: Partial<typeof config>) =>
  chunks.map((c) => ({ contentHash: c.contentHash, ...config, ...overrides, vector: "[1]" }));

describe("prepareChunks", () => {
  it("numbers chunks by position in the page and hashes the exact embedded text", () => {
    expect(chunks.map((c) => c.position)).toEqual(chunks.map((_, i) => i));
    expect(chunks[0]?.text.startsWith(`${chunks[0]?.context}\n\n`)).toBe(true);
    expect(new Set(chunks.map((c) => c.contentHash)).size).toBe(chunks.length);
  });
});

describe("planEmbeddings", () => {
  it("reuses every vector when content, model, dimensions and input type all match", () => {
    const { toEmbed, reusable } = planEmbeddings(chunks, config, storedFor({}));
    expect(toEmbed).toEqual([]);
    expect(reusable.size).toBe(chunks.length);
  });

  it.each([
    ["model", { model: "voyage-4-lite" }],
    ["dimensions", { dims: 512 }],
    ["input type", { inputType: "query" }],
  ])("re-embeds everything when the %s differs", (_, overrides) => {
    expect(planEmbeddings(chunks, config, storedFor(overrides)).toEmbed).toHaveLength(
      chunks.length,
    );
  });

  it("re-embeds a chunk whose text changed", () => {
    const stored = storedFor({}).slice(1);
    expect(planEmbeddings(chunks, config, stored).toEmbed).toEqual([chunks[0]]);
  });

  it("embeds identical texts only once", () => {
    const twice = [...chunks, ...chunks.map((c) => ({ ...c, page: "copy.html" }))];
    expect(planEmbeddings(twice, config, []).toEmbed).toHaveLength(chunks.length);
  });
});

describe("batchChunks", () => {
  const fake = (tokenCount: number) => ({ tokenCount }) as PreparedChunk;
  const byCount = (max: number) => [{ max, of: (c: PreparedChunk) => c.tokenCount }];
  const sizes = (batches: PreparedChunk[][]) => batches.map((b) => b.map((c) => c.tokenCount));

  it("respects the item limit and the token limit", () => {
    expect(sizes(batchChunks([fake(1), fake(1), fake(1)], 2, byCount(100)))).toEqual([[1, 1], [1]]);
    expect(sizes(batchChunks([fake(60), fake(60), fake(10)], 10, byCount(100)))).toEqual([
      [60],
      [60, 10],
    ]);
  });

  it("puts a chunk bigger than the token limit in a batch of its own", () => {
    expect(batchChunks([fake(500)], 10, byCount(100))).toHaveLength(1);
  });

  it("sizes batches by any function, e.g. the token upper bound", () => {
    const items = [1, 2, 3].map(
      (n) => ({ tokenCount: 1, text: "x".repeat(n * 10) }) as PreparedChunk,
    );
    const batches = batchChunks(items, 10, [{ max: 35, of: (c) => c.text.length }]);
    expect(batches.map((b) => b.map((c) => c.text.length))).toEqual([[10, 20], [30]]);
  });

  it("respects every limit at once: a request-size bound and a per-minute estimate cap", () => {
    const items = [5, 5, 5, 5].map(
      (n) => ({ tokenCount: n, text: "x".repeat(n * 10) }) as PreparedChunk,
    );
    const batches = batchChunks(items, 10, [
      { max: 1000, of: (c) => c.text.length }, // never binds here
      { max: 10, of: (c) => c.tokenCount }, // binds: at most 10 estimated tokens per batch
    ]);
    expect(sizes(batches)).toEqual([
      [5, 5],
      [5, 5],
    ]);
  });
});
