// One JSON line per /api/ask request (SPEC §4.7): request id, timings per stage, tokens, cost,
// citation stats and the refusal flag, or the error and what the failed request still counted.

export type LogEntry = Record<string, unknown>;

// The shapes of the providers' API keys (Google, Voyage, Anthropic), and `key=` query values.
// Keys travel in headers, never in messages, so this is a backstop: nothing that looks like a
// key reaches the log even if a provider echoes one back.
const SECRET =
  /\b(?:AIza[0-9A-Za-z_-]{20,}|pa-[0-9A-Za-z_-]{20,}|sk-ant-[0-9A-Za-z_-]{20,})|\b(key=)[^&\s"]+/g;

export const redactSecrets = (text: string) =>
  text.replace(SECRET, (_match, keyParam?: string) =>
    keyParam ? `${keyParam}[redacted]` : "[redacted]",
  );

/** Writes one line to stdout, where the container's log driver picks it up. */
export function writeLogLine(entry: LogEntry): void {
  const line = JSON.stringify({ event: "ask", at: new Date().toISOString(), ...entry });
  console.log(redactSecrets(line));
}
