# syntax=docker/dockerfile:1
# Images for the deployed demo (SPEC §7, docs/ARCHITECTURE.md). Exact tags; bump them deliberately.
#   app    the Next.js server, standalone output, run as the unprivileged `node` user
#   tools  the repo's npm scripts (migrations, budget, quota, health) for one-off jobs
# Both build for linux/amd64 and linux/arm64, so the instance can be x86 or Graviton.

FROM node:24.22.1-bookworm-slim AS deps
WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1
COPY package.json package-lock.json ./
RUN npm ci

FROM deps AS build
COPY . .
ENV NEXT_OUTPUT=standalone
RUN npm run build

FROM node:24.22.1-bookworm-slim AS app
WORKDIR /app
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 PORT=3000 HOSTNAME=0.0.0.0
# The commit the image was built from, reported by GET /api/health as `version`.
ARG BUILD_SHA=""
ENV BUILD_SHA=$BUILD_SHA
COPY --from=build --chown=node:node /app/.next/standalone ./
COPY --from=build --chown=node:node /app/.next/static ./.next/static
USER node
EXPOSE 3000
# Ready when the database answers and the corpus is ingested (200); see docs/ARCHITECTURE.md.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["node", "-e", "fetch('http://127.0.0.1:3000/api/health').then(r=>process.exit(r.ok?0:1),()=>process.exit(1))"]
CMD ["node", "server.js"]

FROM deps AS tools
COPY . .
ARG BUILD_SHA=""
ENV BUILD_SHA=$BUILD_SHA NPM_CONFIG_UPDATE_NOTIFIER=false
USER node
# Run any script with: docker compose run --rm tools npm run <script>
CMD ["npm", "run", "health"]
