#!/usr/bin/env bash
# Restores a dump into the deployed database. Run on the instance: deploy/restore.sh <file> [opts]
#   deploy/restore.sh backups/docqa-<stamp>.dump --clean --if-exists   a backup, over the live data
#   deploy/restore.sh corpus.dump --data-only                         the corpus, into a migrated schema
# Extra options go to pg_restore. Stop the app first for a full restore: docker compose stop app
set -euo pipefail
# Git Bash would rewrite container paths like /tmp/x into Windows paths; no effect on Linux.
export MSYS_NO_PATHCONV=1
here="$(cd "$(dirname "$0")" && pwd)"
# Relative to deploy/, where compose runs: Docker gets a path that means the same thing on Linux
# and under Git Bash.
dump="$(realpath --relative-to="$here" "${1:?usage: deploy/restore.sh <file.dump> [pg_restore options]}")"
shift
cd "$here"
name="restore-$(date -u +%Y%m%dT%H%M%SZ).dump"
docker compose cp "$dump" "db:/tmp/$name"
docker compose exec -T db pg_restore -U docqa -d docqa --no-owner --exit-on-error "$@" "/tmp/$name"
docker compose exec -T db rm -f "/tmp/$name"
echo "restored $dump"
