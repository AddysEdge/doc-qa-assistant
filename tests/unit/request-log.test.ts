// The request log's line format and its secret redaction.
import { afterEach, describe, expect, it, vi } from "vitest";
import { redactSecrets, writeLogLine } from "../../src/lib/api/request-log";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("redactSecrets", () => {
  it("masks anything shaped like a provider key, and key= query values", () => {
    const google = "AIza" + "x".repeat(35);
    const voyage = "pa-" + "y".repeat(40);
    const anthropic = "sk-ant-" + "z".repeat(40);
    const text = `failed: ${google} ${voyage} ${anthropic} https://h/v1?key=abc123&alt=sse`;
    expect(redactSecrets(text)).toBe(
      "failed: [redacted] [redacted] [redacted] https://h/v1?key=[redacted]&alt=sse",
    );
  });

  it("leaves ordinary text alone", () => {
    const text = "Gemini returned 503: This model is currently experiencing high demand (pa-1).";
    expect(redactSecrets(text)).toBe(text);
  });
});

describe("writeLogLine", () => {
  it("writes one JSON line with the event name and a timestamp, redacted", () => {
    const out = vi.spyOn(console, "log").mockImplementation(() => {});
    writeLogLine({ requestId: "r1", detail: `echo AIza${"k".repeat(35)}` });
    expect(out).toHaveBeenCalledTimes(1);
    const line = JSON.parse(out.mock.calls[0]![0] as string);
    expect(line).toMatchObject({ event: "ask", requestId: "r1", detail: "echo [redacted]" });
    expect(new Date(line.at).toISOString()).toBe(line.at);
  });
});
