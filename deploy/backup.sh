#!/usr/bin/env bash
# Backs up the deployed database (pg_dump custom format) to deploy/backups/, keeping the newest
# KEEP files (default 14). Run on the instance from anywhere: deploy/backup.sh
# The dump holds the corpus, the spend ledger and quota counts; it holds no API keys.
set -euo pipefail
# Git Bash would rewrite container paths like /tmp/x into Windows paths; no effect on Linux.
export MSYS_NO_PATHCONV=1
cd "$(dirname "$0")"
keep="${KEEP:-14}"
mkdir -p backups
chmod 700 backups
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
docker compose exec -T db pg_dump -U docqa -d docqa -Fc -f "/tmp/docqa-$stamp.dump"
docker compose cp "db:/tmp/docqa-$stamp.dump" "backups/docqa-$stamp.dump"
docker compose exec -T db rm -f "/tmp/docqa-$stamp.dump"
chmod 600 "backups/docqa-$stamp.dump"
# Oldest first past the newest $keep.
ls -1t backups/docqa-*.dump | tail -n +"$((keep + 1))" | xargs -r rm --
echo "wrote backups/docqa-$stamp.dump ($(du -h "backups/docqa-$stamp.dump" | cut -f1))"
