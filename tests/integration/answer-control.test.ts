// The deliberately degraded control protocol (answer-units-3-control-1) on the real answer path,
// with fake providers on the test database: the prompt leaves out the 4 top-ranked retrieved
// passages, only delivered passages can be cited, every retrieved source stays on the outcome,
// and every other protocol delivers exactly what it did before.
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { answerQuestion, type AnswerDeps } from "../../src/lib/answer/answer";
import { pricingFor } from "../../src/lib/cost/pricing";
import { SpendGuard } from "../../src/lib/cost/spend-guard";
import { runMigrations } from "../../src/lib/db/migrate";
import { requireEnv } from "../../src/lib/env";
import { ingestPages } from "../../src/lib/ingest/ingest";
import type { ChatModel, ChatRequest, ChatResult } from "../../src/lib/llm/chat";
import { createFakeChat } from "../helpers/fake-chat";
import { createFakeEmbedder } from "../helpers/fake-embedder";
import { FIXTURE_BASE_URL, FIXTURE_PAGES, fixturePage } from "../helpers/fixtures";

const FREE = { inputPerMTok: 0, outputPerMTok: 0 };
const QUESTION = "Which index type handles equality and range queries on sortable data?";
let client: pg.Client;
const { embedder } = createFakeEmbedder("fake-hash-v1");

beforeAll(async () => {
  client = new pg.Client({ connectionString: requireEnv("TEST_DATABASE_URL") });
  await client.connect();
  const { rows } = await client.query<{ db: string }>("SELECT current_database() AS db");
  if (!rows[0]?.db.endsWith("_test")) throw new Error(`Refusing to wipe "${rows[0]?.db}"`);
  await client.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
  await runMigrations(client, path.resolve("db/migrations"));
  const report = await ingestPages({
    client,
    corpus: "test",
    baseUrl: FIXTURE_BASE_URL,
    pages: FIXTURE_PAGES.map(fixturePage),
    embedder,
    pricing: FREE,
    guard: new SpendGuard(1),
  });
  if (report.stopped) throw new Error(report.stopped);
});

afterAll(async () => {
  await client?.end();
});

const idsIn = (req: ChatRequest) =>
  [...req.userMessage.matchAll(/<source id="(S\d+)"/g)].map((m) => m[1]!);

/** A structured fake that cites `pick(ids)` of whatever the prompt delivered. */
function fake(pick: (ids: string[]) => string, answerProtocol?: ChatModel["answerProtocol"]) {
  const { chat, stats } = createFakeChat(
    (req): Partial<ChatResult> => ({
      text: JSON.stringify({
        kind: "answer",
        units: [
          {
            sentence: "B-tree indexes handle equality and range queries.",
            sources: [pick(idsIn(req))],
          },
        ],
      }),
    }),
    { structuredOutput: true },
  );
  return { chat: answerProtocol ? { ...chat, answerProtocol } : chat, stats };
}

const deps = (chat: AnswerDeps["chat"]): AnswerDeps => ({
  client,
  embedder,
  embedPricing: FREE,
  chat,
  priceOf: pricingFor,
  budget: new SpendGuard(1),
  corpus: "test",
  k: 8,
  retryBackoffMs: () => 0,
});

describe("the control protocol on the answer path", () => {
  it("leaves the four top-ranked passages out of the prompt and keeps every retrieved source", async () => {
    const { chat, stats } = fake((ids) => ids[0]!, "answer-units-3-control-1");
    const outcome = await answerQuestion(QUESTION, deps(chat));
    const retrieved = outcome.sources.map((s) => s.id);
    expect(retrieved.length).toBeGreaterThan(4);
    const sent = idsIn(stats.requests[0]!);
    expect(sent).toEqual(retrieved.slice(4));
    for (const withheld of retrieved.slice(0, 4))
      expect(stats.requests[0]!.userMessage).not.toContain(`<source id="${withheld}"`);
    expect(outcome.delivery).toEqual({
      protocol: "answer-units-3-control-1",
      withheldTopRanked: 4,
      deliveredIds: retrieved.slice(4),
      withheldIds: retrieved.slice(0, 4),
    });
    expect(outcome.structured?.protocol).toBe("answer-units-3-control-1");
    expect(outcome.kind).toBe("answer");
  });

  it("can't cite a withheld passage: it's rejected like any id the prompt didn't contain", async () => {
    const { chat } = fake(() => "S1", "answer-units-3-control-1");
    const outcome = await answerQuestion(QUESTION, deps(chat));
    expect(outcome.kind).toBe("refusal");
    expect(outcome.refusalReason).toBe("validation_failed");
    expect(outcome.structured?.problems.map((p) => p.code)).toContain("invalid_source_id");
  });

  it("delivers every retrieved passage, exactly as before, under the normal protocols", async () => {
    for (const answerProtocol of [undefined, "answer-units-3"] as const) {
      const { chat, stats } = fake((ids) => ids[0]!, answerProtocol);
      const outcome = await answerQuestion(QUESTION, deps(chat));
      expect(idsIn(stats.requests[0]!)).toEqual(outcome.sources.map((s) => s.id));
      expect(outcome.delivery).toBeUndefined();
      expect(outcome.kind).toBe("answer");
      expect(outcome.sources[0]!.id).toBe("S1");
    }
  });
});
