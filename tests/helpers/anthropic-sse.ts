// Server-sent event bodies for the production Anthropic adapter on a fake fetch.

export const sse = (events: object[]) =>
  events
    .map((e) => `event: ${(e as { type: string }).type}\ndata: ${JSON.stringify(e)}\n\n`)
    .join("");

/** The opening event of an Opus 5.5 answer; usage "absent" leaves usage out. */
export function messageStart(usage: unknown) {
  const message: Record<string, unknown> = {
    id: "msg_1",
    type: "message",
    role: "assistant",
    model: "claude-opus-5-5",
    content: [],
    stop_reason: null,
    stop_sequence: null,
    stop_details: null,
  };
  if (usage !== "absent") message.usage = usage;
  return { type: "message_start", message };
}

/** A valid reply under the structured answer protocol, which the Anthropic adapter uses. */
export const UNITS_REPLY = JSON.stringify({
  kind: "answer",
  units: [{ sentence: "B-trees handle range queries.", sources: ["S1"] }],
});

/** A streamed answer whose message_start and message_delta carry the given usage ("absent" omits it). */
export function answerStream(startUsage: unknown, deltaUsage: unknown): string {
  const delta: Record<string, unknown> = {
    type: "message_delta",
    delta: { stop_reason: "end_turn", stop_sequence: null },
  };
  if (deltaUsage !== "absent") delta.usage = deltaUsage;
  return sse([
    messageStart(startUsage),
    { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
    {
      type: "content_block_delta",
      index: 0,
      delta: { type: "text_delta", text: UNITS_REPLY },
    },
    { type: "content_block_stop", index: 0 },
    delta,
    { type: "message_stop" },
  ]);
}
