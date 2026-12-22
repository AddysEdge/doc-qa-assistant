import pg from "pg";
import { answerQuestion } from "../answer/answer";
import { assertServingProtocol, readAppConfig, type AppConfig } from "../config";
import { LedgerBudget } from "../cost/ledger";
import { pricingFor } from "../cost/pricing";
import { withProviderQuota } from "../cost/quota";
import { meterBudget, SpendGuard, stackBudgets } from "../cost/spend-guard";
import { createChatModel } from "../llm/create-chat";
import { EMBEDDING_DIMS } from "../llm/embedder";
import { createVoyageEmbedder } from "../llm/voyage";
import type { AskDeps } from "./ask";

let shared: { config: AppConfig; pool: pg.Pool } | undefined;
let cached: AskDeps | undefined;

/** The settings and the database pool, built once per server process and shared by the routes. */
export function getServerContext(): { config: AppConfig; pool: pg.Pool } {
  if (shared) return shared;
  const config = readAppConfig();
  assertServingProtocol(config); // a control protocol is eval-only
  shared = { config, pool: new pg.Pool({ connectionString: config.databaseUrl, max: 5 }) };
  return shared;
}

/**
 * Real dependencies for /api/ask, built once per server process. Every request gets its own
 * per-request SpendGuard stacked on the shared Postgres ledger, so both caps apply to every call.
 * The stack is metered, so the request log can show what a failed request counted.
 */
export function getAskDeps(): AskDeps {
  if (cached) return cached;
  const { config, pool } = getServerContext();
  const embedder = createVoyageEmbedder({
    apiKey: config.voyageApiKey,
    model: config.embedModel,
    dims: EMBEDDING_DIMS,
  });
  const chat = withProviderQuota(
    createChatModel(config),
    config.answerProvider,
    pool,
    config.geminiTier,
  );
  // The deployed demo sets DAILY_CAP_USD; the cap is checked under the ledger's row lock.
  const ledger = new LedgerBudget(pool, config.budgetName, { dailyCapUsd: config.dailyCapUsd });

  cached = {
    deadlineMs: config.timeoutMs + 30_000,
    async run(question, { signal, onProgress, onSpend }) {
      const meter = meterBudget(stackBudgets([new SpendGuard(config.requestCapUsd), ledger]));
      try {
        return await answerQuestion(
          question,
          {
            client: pool, // never one connection for the whole request: see AnswerDeps.client
            embedder,
            embedPricing: pricingFor(config.embedModel),
            chat,
            priceOf: pricingFor,
            budget: meter.budget,
            corpus: "main",
            k: config.k,
            retrieval: { mode: config.retrievalMode },
          },
          { signal, onProgress },
        );
      } finally {
        onSpend?.({ countedUsd: meter.countedUsd(), calls: meter.calls });
      }
    },
  };
  return cached;
}
