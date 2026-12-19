# PostgreSQL documentation Q&A

A TypeScript and Next.js app that answers questions about PostgreSQL 18 using cited documentation.
It retrieves passages with pgvector, validates every sentence's source references on the server,
and streams the validated answer or a refusal over Server-Sent Events (SSE).

**Stack:** TypeScript · Next.js 16 · PostgreSQL 18 with pgvector · Voyage `voyage-4` embeddings ·
Claude Haiku 5.5 for answers · Claude Sonnet 5.5 as the evaluation judge · Vitest · Docker
Compose with Caddy · GitHub Actions

## Highlights

- **Citations are enforced, not requested.** The model answers in structured sentence units that
  name their sources. The server checks every cited ID against the passages it offered and
  substitutes a refusal when a check fails, so unvalidated text never reaches the browser.
- **Retrieval compared on development data.** On 60 answerable development questions, recall@8
  rose from 80.9% with hybrid retrieval to 94.9% with vector-only search. A selection rule fixed
  before the experiments then chose vector-only.
- **An evaluation harness with a CI quality gate.** An AI judge scores correctness and citation
  support. The gate compares a smoke run with a committed baseline using noise-aware allowances,
  and it blocked a deliberately degraded change.
- **Spending is bounded in the database.** A Postgres ledger reserves each call's estimated cost
  before dispatch, settles reported usage, and stops new calls on an overrun.
- **Tested and packaged.** Unit and integration tests run with fake providers and no API keys.
  A Compose stack behind Caddy passed a local deployment rehearsal.

## Results on development data

| Measurement                                             | Result                                                                                                                                                                             |
| ------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Corpus                                                  | 2,500 chunks from 392 of the 393 pinned documentation pages                                                                                                                        |
| Retrieval on 60 answerable development questions        | Recall@8 of 80.9% for hybrid retrieval and 94.9% for vector-only search, measured with cached embeddings                                                                           |
| Gate positive control on 30 development smoke questions | A deliberately degraded answer protocol dropped AI-judged correctness from 100.0% to 26.5% and citation support from 99.6% to 88.2%. The gate blocked it                           |
| Clean demonstration on 30 development smoke questions   | AI-judged correctness of 90.9% against the 100.0% baseline and 2 validation refusals in 30 failed the gate. Citation support was 100.0%, and no forged citation reached the client |

Every figure comes from development data. The values and their sources are in
[`evidence/development-metrics.json`](evidence/development-metrics.json), which names each
committed result file in the private repository by path and Git blob ID. Correctness and citation
support are Claude Sonnet 5.5 judgments, AI-reviewed. Independent human validation is incomplete.
Source-ID validation only shows that citations point to passages retrieved for the request.
Performance at scale is unmeasured.

## Project status

- **Done:** the cited answer pipeline, the evaluation harness, the spending ledger, CI checks, and
  deployment assets that passed a local rehearsal.
- **Incomplete:** the CI quality-gate milestone (M5). The gate detected the positive control, but
  M5 also requires a passing clean demonstration, and the clean demonstration failed.
- **Pending:** AWS deployment and live HTTPS. Nothing is hosted.

## Request path

1. **Retrieve evidence.** A pinned PostgreSQL corpus is chunked and indexed in Postgres. The
   deployment template uses Voyage `voyage-4`, pgvector HNSW cosine search, and up to eight
   passages. Hybrid retrieval is available for comparison and combines vector and full-text
   rankings using reciprocal rank fusion.
   [Corpus manifest](corpus/manifest.json) · [Retrieval](src/lib/retrieval/search.ts) · [Deployment settings](deploy/app.env.example)
2. **Generate a structured answer.** Claude Haiku 5.5 receives the passages as data. The
   `answer-units-1` protocol asks for sentence units with explicit source IDs, or an
   evidence-based refusal. [Protocol](src/lib/answer/protocol.ts)
3. **Validate before delivery.** The server buffers the result and checks each rendered sentence
   against the source IDs offered to the model. Malformed or uncited output becomes a refusal.
   The SSE path can send progress and sources while the answer is still buffered.
   [Answer pipeline](src/lib/answer/answer.ts) · [SSE events](src/lib/api/events.ts)
4. **Account for calls.** A Postgres ledger reserves estimated spend before dispatch, settles
   reported usage, and stops new calls on an overrun. The answer-model reservation includes a
   margin and can differ from billed usage. [Ledger](src/lib/cost/ledger.ts) · [Spend guard](src/lib/cost/spend-guard.ts)

[Architecture, evaluation and deployment design](docs/ARCHITECTURE.md)

## Run the checks locally

Use the Node version in [`.nvmrc`](.nvmrc), Git, and Docker with Compose. No API key, model call
or corpus download is needed: the tests use fake providers and fixture passages.

```sh
npm ci
npm run lint
npm run typecheck
npm run test:unit
npm run db:up        # Postgres with pgvector on host port 5433
npm run build
```

Integration tests reset the schema of the dedicated `docqa_test` database, which Compose creates
on a fresh volume. Point `TEST_DATABASE_URL` only at that database:

```sh
TEST_DATABASE_URL=postgres://docqa:docqa@127.0.0.1:5433/docqa_test npm run test:integration
```

In PowerShell, set `$env:TEST_DATABASE_URL` first, then run `npm run test:integration`.

Answering live questions needs Voyage and Anthropic API keys in `.env` (see
[`.env.example`](.env.example)), the pinned corpus (`npm run corpus:fetch`), and ledger rows
created with `npm run budget -- create`. `npm run ingest` previews the paid embedding run; a real
run needs `--yes`, a cost cap and a ledger row. Every provider call costs money and goes through
the spend guard.

## What this snapshot contains

This repository is a curated public snapshot of a private project.

| Path                                                        | Contents                                                                                              |
| ----------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `src/app`, `src/lib/api`                                    | The Next.js question form and the ask and health routes                                               |
| `src/lib/ingest`, `retrieval`, `answer`, `citations`, `llm` | Chunking, hybrid and vector retrieval, the answer protocols, citation validation and provider clients |
| `src/lib/cost`                                              | The spend guard, Postgres ledger, list prices and request quotas                                      |
| `src/lib/eval`, `scripts/`                                  | The evaluation harness, AI judge, CI gate comparison and command-line tools                           |
| `tests/`                                                    | Unit and integration tests with fake providers and PostgreSQL documentation fixtures                  |
| `db/`, `deploy/`, `Dockerfile`                              | Migrations, the Compose stack behind Caddy, backup and restore scripts, and the app and tools images  |
| `evidence/`                                                 | The aggregate development metrics above, with their private sources                                   |

Not included: the evaluation dataset, labels, AI-review material, per-item results and run
records, held-out results, the paid hosted-gate workflow and its stage scripts, internal design
and operations documents, and the tests that read those private files. The evaluation commands
need that private data to run. Code comments cite the private design documents (`SPEC`,
`M4-PLAN`, `M5-*`), which [the architecture notes](docs/ARCHITECTURE.md) summarize.

## License

[MIT](LICENSE) © 2026 Aditya Rana. The PostgreSQL documentation excerpts and the generated key
word list keep the PostgreSQL License, and the container images are not published. See
[third-party notices](THIRD_PARTY_NOTICES.md).
