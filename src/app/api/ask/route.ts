import { handleAsk } from "../../../lib/api/ask";
import { getAskDeps, getServerContext } from "../../../lib/api/deps";
import { clientKey, RateLimiter, type RateDecision } from "../../../lib/api/rate-limit";

// pg and the provider SDKs need Node, not the Edge runtime. Nothing here may be cached.
export const runtime = "nodejs";
export const dynamic = "force-dynamic";

// One limiter per server process, built from the settings on first use (none when unset).
let limiter: { take: (request: Request) => RateDecision } | null | undefined;
function rateLimit(request: Request): RateDecision {
  if (limiter === undefined) {
    const settings = getServerContext().config.rateLimit;
    const perIp = settings && new RateLimiter(settings);
    limiter = perIp && { take: (r) => perIp.take(clientKey(r, settings.clientIpHeader)) };
  }
  return limiter?.take(request) ?? { allowed: true };
}

export function POST(request: Request): Promise<Response> {
  return handleAsk(request, getAskDeps, { limit: rateLimit });
}
