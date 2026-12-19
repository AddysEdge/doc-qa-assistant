// The deployed demo's per-IP limit: sliding windows, only allowed requests counted, and only the
// proxy's header trusted.
import { describe, expect, it } from "vitest";
import { clientKey, RateLimiter } from "../../src/lib/api/rate-limit";

const clock = () => {
  let t = 1_000_000;
  return { now: () => t, advance: (ms: number) => (t += ms) };
};

describe("RateLimiter", () => {
  it("allows perMinute requests a minute per key, then says when to retry", () => {
    const c = clock();
    const limiter = new RateLimiter({ perMinute: 2, perDay: null }, c.now);
    expect(limiter.take("a")).toEqual({ allowed: true });
    c.advance(10_000);
    expect(limiter.take("a")).toEqual({ allowed: true });
    expect(limiter.take("a")).toEqual({ allowed: false, window: "minute", retryAfterSeconds: 50 });
    expect(limiter.take("b")).toEqual({ allowed: true }); // another address has its own window
    c.advance(50_000); // the first request is a minute old
    expect(limiter.take("a")).toEqual({ allowed: true });
  });

  it("caps a key's requests over 24 hours, counting only the ones it allowed", () => {
    const c = clock();
    const limiter = new RateLimiter({ perMinute: 1, perDay: 3 }, c.now);
    for (let i = 0; i < 3; i++) {
      expect(limiter.take("a").allowed).toBe(true);
      expect(limiter.take("a").allowed).toBe(false); // refused: not counted toward the day
      c.advance(61_000);
    }
    const refused = limiter.take("a");
    expect(refused).toMatchObject({ allowed: false, window: "day" });
    c.advance(24 * 60 * 60_000);
    expect(limiter.take("a").allowed).toBe(true);
  });
});

describe("clientKey", () => {
  it("reads only the named header, ignoring any forwarded header a client could set", () => {
    const request = new Request("http://app/api/ask", {
      headers: { "x-client-ip": "203.0.113.7", "x-forwarded-for": "198.51.100.1" },
    });
    expect(clientKey(request, "x-client-ip")).toBe("203.0.113.7");
    expect(clientKey(new Request("http://app/"), "x-client-ip")).toBe("unknown");
  });
});
