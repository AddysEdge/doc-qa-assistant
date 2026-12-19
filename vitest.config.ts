import { defineConfig } from "vitest/config";
import { loadDotEnv } from "./src/lib/env.ts";

// Test workers inherit process.env, so this makes TEST_DATABASE_URL from .env visible to them.
loadDotEnv();

export default defineConfig({
  test: {
    projects: [
      { test: { name: "unit", include: ["tests/unit/**/*.test.ts"] } },
      {
        test: {
          name: "integration",
          include: ["tests/integration/**/*.test.ts"],
          // Each file resets the shared test database, so files must not run at the same time.
          fileParallelism: false,
        },
      },
    ],
  },
});
