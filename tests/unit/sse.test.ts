import { describe, expect, it } from "vitest";
import { formatSse, readSse } from "../../src/lib/sse";

function streamOf(chunks: Uint8Array[]): ReadableStream<Uint8Array> {
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(chunk);
      controller.close();
    },
  });
}

async function collect(stream: ReadableStream<Uint8Array>) {
  const messages = [];
  for await (const message of readSse(stream)) messages.push(message);
  return messages;
}

describe("SSE framing", () => {
  it("formats one event per frame, with newlines in data escaped by JSON", () => {
    expect(formatSse("answer", { text: "a\nb" })).toBe('event: answer\ndata: {"text":"a\\nb"}\n\n');
  });

  it("reads back what it wrote", async () => {
    const bytes = new TextEncoder().encode(
      formatSse("status", { phase: "retrieving" }) + formatSse("done", { ok: true }),
    );
    expect(await collect(streamOf([bytes]))).toEqual([
      { event: "status", data: { phase: "retrieving" } },
      { event: "done", data: { ok: true } },
    ]);
  });

  it("handles frames and multi-byte characters split across chunks", async () => {
    const bytes = new TextEncoder().encode(formatSse("answer", { text: "índice ✓" }));
    const chunks = Array.from(bytes, (b) => new Uint8Array([b])); // one byte per chunk
    expect(await collect(streamOf(chunks))).toEqual([
      { event: "answer", data: { text: "índice ✓" } },
    ]);
  });
});
