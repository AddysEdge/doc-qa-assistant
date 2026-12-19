import type { NextConfig } from "next";

// The deployment image sets NEXT_OUTPUT=standalone to bundle a self-contained server
// (docs/ARCHITECTURE.md). Local `npm run build` and `npm start` keep Next's defaults.
const config: NextConfig = {
  // Don't advertise the framework in every response (X-Powered-By).
  poweredByHeader: false,
  ...(process.env.NEXT_OUTPUT === "standalone" && { output: "standalone" as const }),
};

export default config;
