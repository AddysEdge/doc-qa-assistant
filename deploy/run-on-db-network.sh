#!/usr/bin/env bash
# Runs one npm script in a throwaway Linux container on the database's Docker network, from a
# clean clone of the committed HEAD. For a machine whose Windows-to-Docker port relay is degraded
# (on 2026-11-15: SELECT 1 p95 about 920 ms and connection timeouts, which crashed an eval and
# inflated its latencies); inside the network the database is reached directly.
#
# Settings and provider keys come from .env through --env-file and are never printed. DATABASE_URL
# is rewritten to the db service. Files the command creates under eval/results, results and notes
# are copied into <outdir>, never over existing files; move them into the repo yourself.
# It refuses to start unless the checkout is clean, so the run's recorded commit is what ran.
#
# Usage (Git Bash): deploy/run-on-db-network.sh <outdir> <npm script> [args...]
#   deploy/run-on-db-network.sh ../out eval -- --subset smoke --config k-4 --runs 1 --max-generation-calls 65 --yes
set -euo pipefail
# Docker on Windows needs C:/... paths; Git Bash's pwd gives /c/..., and pwd -W converts it.
winpath() { (cd "$1" && (pwd -W 2>/dev/null || pwd)); }
repo="$(winpath "$(dirname "$0")/..")"
outdir="$1"; shift
container=doc-qa-assistant-db-1
net=$(docker inspect "$container" --format '{{range $k,$v := .NetworkSettings.Networks}}{{$k}}{{end}}')
DATABASE_URL="$(grep '^DATABASE_URL=' "$repo/.env" | cut -d= -f2- | sed -E 's#@[^/]+/#@db:5432/#')"
export DATABASE_URL
if [ -n "$(git -C "$repo" status --porcelain)" ]; then
  echo "refusing: commit or stash your changes first" >&2
  exit 3
fi
mkdir -p "$outdir"
# EVAL_BUDGET_NAME or ANSWER_PROTOCOL set in the calling shell overrides .env for this one run
# only, e.g. EVAL_BUDGET_NAME=eval-run ANSWER_PROTOCOL=answer-units-3 deploy/run-on-db-network.sh ...
override=()
for name in EVAL_BUDGET_NAME ANSWER_PROTOCOL; do
  if [ -n "${!name:-}" ]; then
    export "${name?}"
    override+=(-e "$name")
    echo "$name for this run: ${!name}"
  fi
done
MSYS_NO_PATHCONV=1 docker run --rm --name docqa-live --network "$net" \
  --env-file "$repo/.env" -e DATABASE_URL "${override[@]}" \
  -v "$repo:/src:ro" -v "$(winpath "$outdir"):/out" -v docqa-linux-modules:/work/node_modules \
  node:24.22.1-bookworm-slim bash -c '
    set -e
    command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git >/dev/null 2>&1)
    git config --global --add safe.directory "*"
    git clone -q /src /tmp/r && cp -a /tmp/r/. /work/
    [ -d /src/data ] && cp -a /src/data /work/
    [ -d /src/notes ] && cp -a /src/notes /work/
    cd /work
    npm ci --no-audit --no-fund --loglevel=error >/dev/null
    echo "container: $(node --version), commit $(git rev-parse --short HEAD)"
    touch /tmp/started
    set +e
    npm run --silent "$@"
    code=$?
    set -e
    for d in eval/results results notes; do
      [ -d "$d" ] && find "$d" -type f -newer /tmp/started -print0 | xargs -0 -r cp --parents -t /out
    done
    echo "copied back: $(find /out -type f | wc -l) file(s)"
    exit $code
  ' bash "$@"
