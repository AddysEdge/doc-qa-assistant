// Prints the same readiness report as GET /api/health, from the settings in .env. Makes no
// provider call.
//   npm run health        exit 0 when the database and corpus are ready, 1 otherwise
import pg from "pg";
import { checkHealth } from "../src/lib/api/health";
import { readAppConfig } from "../src/lib/config";
import { loadDotEnv } from "../src/lib/env";
import { EMBEDDING_DIMS } from "../src/lib/llm/embedder";

loadDotEnv();
const config = readAppConfig();
const pool = new pg.Pool({
  connectionString: config.databaseUrl,
  max: 2,
  connectionTimeoutMillis: 5_000,
});
try {
  const report = await checkHealth({
    pool,
    corpus: "main",
    embedModel: config.embedModel,
    dims: EMBEDDING_DIMS,
    answerProvider: config.answerProvider,
    answerModel: config.answerModel,
    tier: config.geminiTier,
    budgetName: config.budgetName,
    dailyCapUsd: config.dailyCapUsd,
  });
  console.log(JSON.stringify(report, null, 2));
  process.exitCode = report.status === "ok" ? 0 : 1;
} finally {
  await pool.end();
}
