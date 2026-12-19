import { vi } from "vitest";

/**
 * A fake fetch whose response headers arrive at once but whose body never does. Like a real
 * fetch, aborting the request errors the body that's still streaming.
 */
export const stalledBody = (status = 200) =>
  vi.fn<typeof fetch>(
    async (_, init) =>
      new Response(
        new ReadableStream({
          start(controller) {
            init?.signal?.addEventListener("abort", () => controller.error(init.signal!.reason));
          },
        }),
        { status, headers: { "content-type": "application/json" } },
      ),
  );
