// The deployed demo's per-IP limit (SPEC §4.9). One process, in memory: the demo runs one app
// container, and a restart only forgets recent counts (the daily spend cap lives in Postgres).

const MINUTE_MS = 60_000;
const DAY_MS = 24 * 60 * MINUTE_MS;
// Bounds memory if many addresses show up: the oldest-seen keys are dropped first.
const MAX_KEYS = 10_000;

export type RateDecision =
  { allowed: true } | { allowed: false; window: "minute" | "day"; retryAfterSeconds: number };

/** Sliding one-minute and 24-hour windows per key. Only allowed requests are counted. */
export class RateLimiter {
  private readonly hits = new Map<string, number[]>();

  constructor(
    private readonly limits: { perMinute: number | null; perDay: number | null },
    private readonly now: () => number = () => Date.now(),
  ) {}

  take(key: string): RateDecision {
    const now = this.now();
    const recent = (this.hits.get(key) ?? []).filter((t) => now - t < DAY_MS);
    const lastMinute = recent.filter((t) => now - t < MINUTE_MS);
    const { perMinute, perDay } = this.limits;
    const wait = (oldest: number, windowMs: number) =>
      Math.max(1, Math.ceil((oldest + windowMs - now) / 1000));
    if (perMinute !== null && lastMinute.length >= perMinute) {
      this.hits.set(key, recent);
      return {
        allowed: false,
        window: "minute",
        retryAfterSeconds: wait(lastMinute[0]!, MINUTE_MS),
      };
    }
    if (perDay !== null && recent.length >= perDay) {
      this.hits.set(key, recent);
      return { allowed: false, window: "day", retryAfterSeconds: wait(recent[0]!, DAY_MS) };
    }
    this.hits.delete(key); // re-inserted last, so Map order tracks recency
    this.hits.set(key, [...recent, now]);
    if (this.hits.size > MAX_KEYS) this.hits.delete(this.hits.keys().next().value!);
    return { allowed: true };
  }
}

/**
 * The client's address from the single header the proxy sets (Caddy: header_up X-Client-IP
 * {remote_host}). Any other forwarded header is ignored, so a client can't pick its own key.
 */
export function clientKey(request: Request, header: string): string {
  return request.headers.get(header)?.trim() || "unknown";
}
