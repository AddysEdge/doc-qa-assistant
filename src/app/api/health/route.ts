import { getServerContext } from "../../../lib/api/deps";
import { handleHealth } from "../../../lib/api/health";
import { EMBEDDING_DIMS } from "../../../lib/llm/embedder";

// Reads the database on every call; nothing here may be cached.
export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export function GET(): Promise<Response> {
  return handleHealth(() => {
    const { config, pool } = getServerContext();
    return {
      pool,
      corpus: "main",
      embedModel: config.embedModel,
      dims: EMBEDDING_DIMS,
      answerProvider: config.answerProvider,
      answerModel: config.answerModel,
      tier: config.geminiTier,
      budgetName: config.budgetName,
      dailyCapUsd: config.dailyCapUsd,
    };
  });
}
