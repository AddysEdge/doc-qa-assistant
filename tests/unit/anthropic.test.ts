import type { BetaMessage } from "@anthropic-ai/sdk/resources/beta/messages/messages";
import { describe, expect, it, vi } from "vitest";
import { createAnthropicChatModel, toChatResult } from "../../src/lib/llm/anthropic";
import { ProviderError, ProviderTimeoutError } from "../../src/lib/llm/errors";

const sse = (events: object[]) =>
  events
    .map((e) => `event: ${(e as { type: string }).type}\ndata: ${JSON.stringify(e)}\n\n`)
    .join("");

// A minimal but complete streamed response: a thinking block, then the answer text.
const STREAM = sse([
  {
    type: "message_start",
    message: {
      id: "msg_1",
      type: "message",
      role: "assistant",
      model: "claude-opus-5-5",
      content: [],
      stop_reason: null,
      stop_sequence: null,
      stop_details: null,
      usage: {
        input_tokens: 1200,
        output_tokens: 1,
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 0,
      },
    },
  },
  {
    type: "content_block_start",
    index: 0,
    content_block: { type: "thinking", thinking: "", signature: "" },
  },
  { type: "content_block_delta", index: 0, delta: { type: "signature_delta", signature: "sig" } },
  { type: "content_block_stop", index: 0 },
  { type: "content_block_start", index: 1, content_block: { type: "text", text: "" } },
  { type: "content_block_delta", index: 1, delta: { type: "text_delta", text: "B-trees handle " } },
  { type: "content_block_delta", index: 1, delta: { type: "text_delta", text: "ranges [S1]." } },
  { type: "content_block_stop", index: 1 },
  {
    type: "message_delta",
    delta: { stop_reason: "end_turn", stop_sequence: null },
    usage: { output_tokens: 321 },
  },
  { type: "message_stop" },
]);

function fakeFetch(
  respond: (url: string, body: Record<string, unknown>) => Response | Promise<Response>,
) {
  return vi.fn<typeof fetch>(async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    return respond(url, JSON.parse((init?.body as string) ?? "{}"));
  });
}

const model = (
  fetchFn: typeof fetch,
  overrides: Partial<Parameters<typeof createAnthropicChatModel>[0]> = {},
) =>
  createAnthropicChatModel({
    apiKey: "test-key",
    model: "claude-opus-5-5",
    fallbackModel: "claude-opus-4-8",
    maxTokens: 4000,
    effort: "medium",
    timeoutMs: 5000,
    fetchFn,
    ...overrides,
  });

const request = { system: "rules", userMessage: "question" };

describe("createAnthropicChatModel.generate", () => {
  it("sends the documented Opus 5.5 settings and nothing that model rejects", async () => {
    const fetchFn = fakeFetch(
      () => new Response(STREAM, { headers: { "content-type": "text/event-stream" } }),
    );
    await model(fetchFn).generate(request);
    const [url, init] = fetchFn.mock.calls[0]!;
    const body = JSON.parse(init!.body as string);
    expect(String(url)).toContain("/v1/messages");
    expect(body).toMatchObject({
      model: "claude-opus-5-5",
      max_tokens: 4000,
      system: "rules",
      messages: [{ role: "user", content: "question" }],
      output_config: { effort: "medium" },
      fallbacks: [{ model: "claude-opus-4-8", max_tokens: 4000 }],
      stream: true,
    });
    expect(body).not.toHaveProperty("temperature");
    expect(body).not.toHaveProperty("thinking");
    expect(new Headers(init!.headers).get("anthropic-beta")).toContain(
      "server-side-fallback-2026-06-01",
    );
  });

  it("omits the fallback and its beta header when the fallback is off", async () => {
    const fetchFn = fakeFetch(
      () => new Response(STREAM, { headers: { "content-type": "text/event-stream" } }),
    );
    await model(fetchFn, { fallbackModel: null }).generate(request);
    const init = fetchFn.mock.calls[0]![1]!;
    expect(JSON.parse(init.body as string)).not.toHaveProperty("fallbacks");
    expect(new Headers(init.headers).get("anthropic-beta") ?? "").not.toContain("fallback");
  });

  it("returns only text blocks, the stop reason and usage, and reports phases", async () => {
    const fetchFn = fakeFetch(
      () => new Response(STREAM, { headers: { "content-type": "text/event-stream" } }),
    );
    const phases: string[] = [];
    const result = await model(fetchFn).generate(request, (p) => phases.push(p));
    expect(result.text).toBe("B-trees handle ranges [S1].");
    expect(result.blocks).toEqual(["thinking", "text"]); // types only, for diagnosis
    expect(result.stopReason).toBe("end_turn");
    expect(result.servedBy).toBe("claude-opus-5-5");
    expect(result.usage).toEqual([
      expect.objectContaining({ model: "claude-opus-5-5", inputTokens: 1200, outputTokens: 321 }),
    ]);
    expect(phases).toEqual(["thinking", "writing"]);
  });

  it.each([
    [429, true],
    [529, true],
    [500, true],
    [400, false],
    [401, false],
  ])("maps HTTP %i to a ProviderError (retryable: %s)", async (status, retryable) => {
    const fetchFn = fakeFetch(() =>
      Response.json({ type: "error", error: { type: "x", message: "nope" } }, { status }),
    );
    const error = await model(fetchFn)
      .generate(request)
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ProviderError);
    expect((error as ProviderError).retryable).toBe(retryable);
  });

  it("maps a network failure to a retryable ProviderError", async () => {
    const fetchFn = vi.fn<typeof fetch>(async () => {
      throw new TypeError("fetch failed");
    });
    await expect(model(fetchFn).generate(request)).rejects.toMatchObject({ retryable: true });
  });

  it("turns a stalled response into a ProviderTimeoutError, which isn't retried", async () => {
    const fetchFn = vi.fn<typeof fetch>(
      (_, init) =>
        new Promise((_, reject) =>
          init?.signal?.addEventListener("abort", () =>
            reject(new DOMException("aborted", "AbortError")),
          ),
        ),
    );
    const error = await model(fetchFn, { timeoutMs: 50 })
      .generate(request)
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ProviderTimeoutError);
    expect((error as ProviderTimeoutError).retryable).toBe(false);
  });

  it("passes a caller's cancellation through instead of calling it a provider failure", async () => {
    const controller = new AbortController();
    const fetchFn = vi.fn<typeof fetch>(
      (_, init) =>
        new Promise((_, reject) =>
          init?.signal?.addEventListener("abort", () =>
            reject(new DOMException("aborted", "AbortError")),
          ),
        ),
    );
    const pending = model(fetchFn).generate({ ...request, signal: controller.signal });
    controller.abort();
    const error = await pending.catch((e: unknown) => e);
    expect(error).not.toBeInstanceOf(ProviderError);
    expect((error as Error).name).toMatch(/AbortError/);
  });
});

describe("createAnthropicChatModel.countInputTokens", () => {
  it("calls the count_tokens endpoint with the same system and message", async () => {
    const fetchFn = fakeFetch(() => Response.json({ input_tokens: 4321 }));
    expect(await model(fetchFn).countInputTokens(request)).toBe(4321);
    const [url, init] = fetchFn.mock.calls[0]!;
    expect(String(url)).toContain("/v1/messages/count_tokens");
    expect(JSON.parse(init!.body as string)).toMatchObject({
      model: "claude-opus-5-5",
      system: "rules",
      messages: [{ role: "user", content: "question" }],
    });
  });
});

describe("toChatResult", () => {
  it("prices each attempt separately when a refusal fallback ran", () => {
    const message = {
      model: "claude-opus-4-8",
      content: [
        { type: "text", text: "Partial " },
        { type: "fallback", from: { model: "claude-opus-5-5" }, to: { model: "claude-opus-4-8" } },
        { type: "text", text: "answer [S1]." },
      ],
      stop_reason: "end_turn",
      stop_details: null,
      usage: {
        input_tokens: 900,
        output_tokens: 50,
        iterations: [
          {
            type: "message",
            model: "claude-opus-5-5",
            input_tokens: 800,
            output_tokens: 20,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
          },
          {
            type: "fallback_message",
            model: "claude-opus-4-8",
            input_tokens: 900,
            output_tokens: 50,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
          },
        ],
      },
    } as unknown as BetaMessage;
    const result = toChatResult(message, "claude-opus-5-5");
    expect(result.text).toBe("Partial answer [S1].");
    expect(result.servedBy).toBe("claude-opus-4-8");
    expect(result.usage.map((u) => [u.kind, u.model, u.inputTokens])).toEqual([
      ["message", "claude-opus-5-5", 800],
      ["fallback_message", "claude-opus-4-8", 900],
    ]);
  });

  it("reports a classifier refusal and its category", () => {
    const message = {
      model: "claude-opus-5-5",
      content: [],
      stop_reason: "refusal",
      stop_details: { type: "refusal", category: "cyber", explanation: null },
      usage: { input_tokens: 10, output_tokens: 0 },
    } as unknown as BetaMessage;
    expect(toChatResult(message, "claude-opus-5-5")).toMatchObject({
      text: "",
      stopReason: "refusal",
      refusalCategory: "cyber",
    });
  });
});

describe("structured output (the answer protocol's schema)", () => {
  const schema = { type: "object", properties: {}, required: [], additionalProperties: false };
  const textStream = (text: string) =>
    STREAM.replace(
      /"text_delta","text":"B-trees handle "[^\n]*\n\n[^\n]*\n[^\n]*"ranges \[S1\]\."/,
      () => `"text_delta","text":${JSON.stringify(text)}`,
    );

  it("says the provider enforces a schema", () => {
    expect(model(fakeFetch(() => Response.json({}))).structuredOutput).toBe(true);
  });

  it("sends the schema as output_config.format with the effort, and on the token count", async () => {
    const fetchFn = fakeFetch((url) =>
      url.includes("count_tokens")
        ? Response.json({ input_tokens: 10 })
        : new Response(STREAM, { headers: { "content-type": "text/event-stream" } }),
    );
    const chat = model(fetchFn, { fallbackModel: null });
    await chat.countInputTokens({ ...request, outputSchema: schema });
    await chat.generate({ ...request, outputSchema: schema });
    const [count, generate] = fetchFn.mock.calls.map(([, init]) =>
      JSON.parse(init!.body as string),
    );
    expect(count.output_config).toEqual({ format: { type: "json_schema", schema } });
    expect(generate.output_config).toEqual({
      effort: "medium",
      format: { type: "json_schema", schema },
    });
    expect(chat.settings).not.toHaveProperty("format"); // the protocol's, not the model's
  });

  it("sends neither without a schema, as before", async () => {
    const fetchFn = fakeFetch((url) =>
      url.includes("count_tokens")
        ? Response.json({ input_tokens: 10 })
        : new Response(STREAM, { headers: { "content-type": "text/event-stream" } }),
    );
    const chat = model(fetchFn);
    await chat.countInputTokens(request);
    await chat.generate(request);
    const [count, generate] = fetchFn.mock.calls.map(([, init]) =>
      JSON.parse(init!.body as string),
    );
    expect(count).not.toHaveProperty("output_config");
    expect(generate.output_config).toEqual({ effort: "medium" });
  });

  it("returns malformed JSON as text: the SDK doesn't parse it, so it's not an unreadable response", async () => {
    const stream = textStream('{"kind":"answer","units":[{"sentence":"cut');
    expect(stream).toContain("cut");
    const fetchFn = fakeFetch(
      () => new Response(stream, { headers: { "content-type": "text/event-stream" } }),
    );
    const result = await model(fetchFn).generate({ ...request, outputSchema: schema });
    expect(result.text).toBe('{"kind":"answer","units":[{"sentence":"cut');
    expect(result.usage).toEqual([
      expect.objectContaining({ inputTokens: 1200, outputTokens: 321 }),
    ]);
  });
});
