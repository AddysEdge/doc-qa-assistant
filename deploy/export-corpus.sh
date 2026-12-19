#!/usr/bin/env bash
# Run on the development machine (Git Bash on Windows): dumps the ingested corpus, the rows of
# `chunks` with their Voyage embeddings, from the local dev database to ./corpus.dump. The
# instance restores it instead of re-embedding, so no Voyage call is made for the deployment.
# The file goes through `docker cp`, never a shell redirect, so PowerShell can't re-encode it.
set -euo pipefail
# Git Bash would rewrite container paths like /tmp/x into Windows paths; no effect on Linux.
export MSYS_NO_PATHCONV=1
container="${DB_CONTAINER:-doc-qa-assistant-db-1}"
docker exec "$container" pg_dump -U docqa -d docqa -Fc --data-only -t chunks -f /tmp/corpus.dump
docker cp "$container:/tmp/corpus.dump" ./corpus.dump
docker exec "$container" rm -f /tmp/corpus.dump
rows="$(docker exec "$container" psql -U docqa -d docqa -At -c "SELECT count(*) FROM chunks WHERE corpus = 'main'")"
echo "wrote corpus.dump: $rows chunks in corpus main ($(du -h corpus.dump | cut -f1))"
