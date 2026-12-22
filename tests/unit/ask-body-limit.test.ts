// POST /api/ask reads at most 16 KiB of body, counted in bytes received. Content-Length is only an
// early hint: it can be absent (chunked uploads), wrong or misleading. Everything goes through
// handleAsk. The last test uses a loopback socket on this machine; nothing leaves it.
import { once } from "node:events";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { text as readText } from "node:stream/consumers";
import { describe, expect, it, vi } from "vitest";
import { handleAsk } from "../../src/lib/api/ask";
import type { LogEntry } from "../../src/lib/api/request-log";
import { outcome, source } from "../helpers/eval-outcomes";

const LIMIT = 16_384;
const QUESTION = "What is a B-tree?";
const ENDPOINT = "http://localhost/api/ask";
const JSON_TYPE = { "content-type": "application/json" };

const encode = (text: string) => new TextEncoder().encode(text);

/** A valid request of exactly `size` bytes: JSON allows trailing spaces. */
const bodyOf = (size: number) => JSON.stringify({ question: QUESTION }).padEnd(size);

/** A Request adds no Content-Length of its own, so one is present only where a test sets it. */
const post = (body: string | undefined, headers: Record<string, string> = {}) =>
  new Request(ENDPOINT, { method: "POST", headers: { ...JSON_TYPE, ...headers }, body });

/** A request whose body is a stream. It's only pulled when read, so pulls can be counted. */
function streamed(
  body: UnderlyingDefaultSource<Uint8Array>,
  headers: Record<string, string> = {},
): Request {
  const init = {
    method: "POST",
    headers: { ...JSON_TYPE, ...headers },
    body: new ReadableStream<Uint8Array>(body, { highWaterMark: 0 }),
    duplex: "half" as const,
  };
  return new Request(ENDPOINT, init);
}

/** Delivers the chunks in order, then closes. */
function chunks(parts: Uint8Array[]) {
  let next = 0;
  return {
    pull: vi.fn((controller: ReadableStreamDefaultController<Uint8Array>) => {
      const part = parts[next++];
      if (part) controller.enqueue(part);
      else controller.close();
    }),
    cancel: vi.fn(() => {}),
  };
}

/** Sends the request through the handler and records what got past validation. */
async function ask(request: Request) {
  const questions: string[] = [];
  const lines: LogEntry[] = [];
  const limit = vi.fn(() => ({ allowed: true as const }));
  const getDeps = vi.fn(() => ({
    deadlineMs: 10_000,
    run: async (question: string) => {
      questions.push(question);
      return outcome("B-trees handle range queries [S1].", [source("S1", "https://example.test")]);
    },
  }));
  const response = await handleAsk(request, getDeps, { log: (entry) => lines.push(entry), limit });
  return { response, body: await response.text(), questions, lines, limit, getDeps };
}

/** Rejected with the existing 413, before the dependencies, the rate limit or any provider. */
function expectTooLarge(result: Awaited<ReturnType<typeof ask>>) {
  const { response, body, lines, limit, getDeps } = result;
  expect(response.status).toBe(413);
  expect(JSON.parse(body)).toEqual({
    code: "body_too_large",
    message: "Request body is too large",
  });
  expect(lines).toEqual([
    {
      requestId: response.headers.get("x-request-id"),
      status: 413,
      outcome: "rejected",
      code: "body_too_large",
    },
  ]);
  expect(getDeps).not.toHaveBeenCalled();
  expect(limit).not.toHaveBeenCalled();
}

describe("POST /api/ask body limit", () => {
  it.each([
    ["well under the limit", 200],
    ["exactly at the limit", LIMIT],
  ])("answers a request %s", async (_, size) => {
    const body = bodyOf(size);
    expect(encode(body)).toHaveLength(size);
    const { response, questions, limit } = await ask(post(body));
    expect(response.status).toBe(200);
    expect(questions).toEqual([QUESTION]);
    expect(limit).toHaveBeenCalledOnce();
  });

  it.each<[string, string | null]>([
    ["without a Content-Length", null],
    ["with an understated Content-Length", "10"],
    ["with an unreadable Content-Length", "many"],
  ])("rejects a body one byte over the limit %s", async (_, declared) => {
    const request = post(bodyOf(LIMIT + 1), declared ? { "content-length": declared } : {});
    // The header must reach the handler as sent, or this wouldn't test it.
    expect(request.headers.get("content-length")).toBe(declared);
    expectTooLarge(await ask(request));
  });

  it("rejects an oversized declared Content-Length without reading the body", async () => {
    const body = chunks([encode(bodyOf(200))]);
    expectTooLarge(await ask(streamed(body, { "content-length": String(LIMIT + 1) })));
    expect(body.pull).not.toHaveBeenCalled();
  });

  it("counts bytes, not characters", async () => {
    const body = JSON.stringify({ question: QUESTION, note: "€".repeat(6000) });
    expect(body.length).toBeLessThan(LIMIT);
    expect(encode(body).length).toBeGreaterThan(LIMIT);
    expectTooLarge(await ask(post(body)));
  });

  it("decodes characters split across chunks", async () => {
    const question = "Was heißt „naïve“ Suche? 🐘";
    const parts = [...encode(JSON.stringify({ question }))].map((byte) => Uint8Array.of(byte));
    const { response, questions } = await ask(streamed(chunks(parts)));
    expect(response.status).toBe(200);
    expect(questions).toEqual([question]);
  });

  it("stops reading at the chunk that crosses the limit, and cancels the rest", async () => {
    // 256 KiB in 4 KiB chunks: four fill the limit exactly and the fifth crosses it.
    const body = chunks(Array.from({ length: 64 }, () => encode(" ".repeat(4096))));
    expectTooLarge(await ask(streamed(body)));
    expect(body.pull).toHaveBeenCalledTimes(5);
    expect(body.cancel).toHaveBeenCalledOnce();
  });

  it.each([
    ["never finishes", () => new Promise<void>(() => {})],
    ["fails", () => Promise.reject(new Error("the sender is gone"))],
  ])("doesn't wait for a sender that goes quiet when cancelling it %s", async (_, cancel) => {
    let sent = false;
    const request = streamed({
      pull(controller) {
        if (sent) return new Promise<void>(() => {}); // nothing more ever arrives
        sent = true;
        controller.enqueue(encode(" ".repeat(LIMIT + 1)));
      },
      cancel,
    });
    expectTooLarge(await ask(request));
  });

  it.each([
    ["malformed JSON", () => streamed(chunks([encode('{"question": '), encode('"What is')]))],
    ["no body", () => post(undefined)],
    [
      "a body that fails partway",
      () =>
        streamed({
          pull(controller) {
            controller.error(new Error("connection lost"));
          },
        }),
    ],
  ])("still answers 400 invalid_json to %s", async (_, request) => {
    const { response, body, getDeps } = await ask(request());
    expect(response.status).toBe(400);
    expect(JSON.parse(body)).toMatchObject({ code: "invalid_json" });
    expect(getDeps).not.toHaveBeenCalled();
  });

  it.each<[string, number, () => UnderlyingDefaultSource<Uint8Array>]>([
    ["reading it", 200, () => chunks([encode(bodyOf(200))])],
    ["rejecting its size", 413, () => chunks([encode(bodyOf(LIMIT + 1))])],
    [
      "rejecting its size, with the cancellation still pending",
      413,
      () => ({ ...chunks([encode(bodyOf(LIMIT + 1))]), cancel: () => new Promise<void>(() => {}) }),
    ],
    ["it fails", 400, () => ({ pull: (controller) => controller.error(new Error("lost")) })],
  ])("releases its lock on the body after %s", async (_, status, body) => {
    const request = streamed(body());
    const { response } = await ask(request);
    expect(response.status).toBe(status);
    expect(request.body!.locked).toBe(false);
  });

  it("gets the 413 to a client that is still uploading", async () => {
    const server = http.createServer((req, res) => {
      // As Next.js does: the Node request itself is the body of the web Request.
      const init = {
        method: "POST",
        headers: JSON_TYPE,
        body: req as unknown as ReadableStream<Uint8Array>,
        duplex: "half" as const,
      };
      void ask(new Request(ENDPOINT, init)).then(({ response, body }) => {
        res.writeHead(response.status, Object.fromEntries(response.headers));
        res.end(body);
      });
    });
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    const { port } = server.address() as AddressInfo;
    const upload = http.request({ host: "127.0.0.1", port, method: "POST", headers: JSON_TYPE });
    upload.on("error", () => {}); // closing it below, mid-upload, may report one
    try {
      const answered = once(upload, "response");
      upload.write(" ".repeat(LIMIT + 1)); // chunked, with no Content-Length, and never ended
      const [response] = (await answered) as [http.IncomingMessage];
      expect(response.statusCode).toBe(413);
      expect(JSON.parse(await readText(response))).toMatchObject({ code: "body_too_large" });
    } finally {
      upload.destroy();
      server.closeAllConnections();
      server.close();
    }
  });
});
