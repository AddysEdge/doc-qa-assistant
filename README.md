# Doc-QA Assistant

[![CI](https://github.com/AddysEdge/doc-qa-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/AddysEdge/doc-qa-assistant/actions/workflows/ci.yml)

A TypeScript and Next.js app that answers questions about PostgreSQL 18 using cited documentation.
A language model asked directly can sound right and be wrong, with nothing to check. This app
answers only from the PostgreSQL 18 manual, names the passage behind every sentence, and refuses
when it can't.

It retrieves passages with pgvector, has the model answer from them, and validates every
sentence's source references on the server before showing anything. Progress and the retrieved
sources arrive first over Server-Sent Events (SSE), then the validated answer or a refusal.

**Stack:** TypeScript · Next.js 16 · PostgreSQL 18 with pgvector · Voyage `voyage-4` embeddings ·
Claude Haiku 5.5 for answers · Claude Sonnet 5.5 as the evaluation judge · Vitest · Docker
Compose with Caddy · GitHub Actions

## Highlights

- **Citations are enforced, not requested.** The model answers in structured sentence units that
  name their sources. The server checks every cited ID against the passages it offered and
  substitutes a refusal when a check fails, so unvalidated text never reaches the browser. The
  check is structural: it shows which passage a sentence points to, not that the sentence is right.
- **Retrieval compared on development data.** On 60 answerable development questions, recall@8
  rose from 80.9% with hybrid retrieval to 94.9% with vector-only search. A selection rule fixed
  before the experiments then chose vector-only. This measures retrieval, not answer accuracy.
- **An evaluation harness with a CI quality gate.** An AI judge scores correctness and citation
  support. The gate compares a smoke run with a committed baseline using noise-aware allowances,
  and it blocked a deliberately degraded change.
- **Spending is reserved before each call.** A Postgres ledger locks the budget row, reserves a
  call's estimated cost before dispatch, settles reported usage, and stops new calls on an
  overrun. It limits what the app starts, not what a provider bills.
- **Two reliability bugs found in review, fixed and pinned by tests.** Concurrent questions could
  deadlock the database connection pool, and the request size limit trusted the client's
  `Content-Length`. The regression tests fail on the original code.
  [What went wrong](docs/ARCHITECTURE.md#two-corrected-bugs)
- **Tested, packaged and deployed once.** 859 unit tests and 273 integration tests against real
  PostgreSQL run with fake providers and no API keys. Of the unit tests, 98 cover an experiment
  that the app doesn't use. The Compose stack ran on AWS EC2 with trusted HTTPS, its database
  recovery was verified, and it was then torn down. [Deployment](docs/DEPLOYMENT.md)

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
  a temporary AWS deployment with trusted HTTPS, a verified database recovery and a full teardown.
  Nothing is hosted now.
- **Paused:** the CI quality-gate milestone (M5). The gate detected the positive control, but
  M5 also requires a passing clean demonstration, and the clean demonstration failed. M5 isn't
  accepted.
- **Incomplete:** independent human validation of the AI judge's scores.
- **Not adopted:** agentic retrieval (M7). A bounded prototype is kept as an
  [experiment that the app doesn't use](docs/ARCHITECTURE.md#agentic-retrieval-experiment-not-adopted).
  It has run only offline, with fake providers. A paid comparison with the current search was
  declined, because against the recorded development baseline it couldn't meet the success
  criteria proposed for it. That conclusion covers only that baseline and those criteria, and any
  real effect is unmeasured.

## Request path

1. **Retrieve evidence.** A pinned PostgreSQL corpus is chunked and indexed in Postgres. The
   selected configuration embeds the question with Voyage `voyage-4`, takes 40 candidates from
   pgvector's HNSW cosine search, and keeps the best eight passages. Hybrid retrieval is
   available for comparison and combines vector and full-text rankings using reciprocal rank
   fusion.
   [Corpus manifest](corpus/manifest.json) · [Retrieval](src/lib/retrieval/search.ts) · [Deployment settings](deploy/app.env.example)
2. **Generate a structured answer.** Claude Haiku 5.5 receives the passages as data. The
   `answer-units-1` protocol asks for sentence units with explicit source IDs, or an
   evidence-based refusal. [Protocol](src/lib/answer/protocol.ts)
3. **Validate before delivery.** The server buffers the result and checks each rendered sentence
   against the source IDs offered to the model. Malformed or uncited output becomes a refusal.
   SSE carries progress and sources while the answer is still buffered; the model's own tokens
   are never streamed.
   [Answer pipeline](src/lib/answer/answer.ts) · [SSE events](src/lib/api/events.ts)
4. **Account for calls.** A Postgres ledger reserves estimated spend before dispatch, settles
   reported usage, and stops new calls on an overrun. The answer-model reservation includes a
   margin and can differ from billed usage. [Ledger](src/lib/cost/ledger.ts) · [Spend guard](src/lib/cost/spend-guard.ts)

[Architecture and evaluation design](docs/ARCHITECTURE.md) · [Deployment](docs/DEPLOYMENT.md)

## Run the checks locally

Use the Node version in [`.nvmrc`](.nvmrc), Git, and Docker with Compose. No API key, model call
or corpus download is needed: the tests use fake providers and fixture passages.

```sh
npm ci
npm run lint
npm run format:check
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

## Ask it a question

This part needs Voyage and Anthropic API keys, and its calls cost money. Every call goes through
the spend guard, and nothing is sent until you create a ledger row for it.

1. Copy [`.env.example`](.env.example) to `.env` and set `VOYAGE_API_KEY` and
   `ANTHROPIC_API_KEY`. Set `RETRIEVAL_MODE=vector` and `ANSWER_MAX_TOKENS=4000` to match the
   [deployed settings](deploy/app.env.example); the template's local defaults differ.
2. Start the database and download the pinned pages. If postgresql.org has changed a page since
   it was pinned, the download reports the difference and stops.

   ```sh
   npm run db:up
   npm run db:migrate
   npm run corpus:fetch
   ```

3. Preview the embedding run, which prints its estimated cost. Then choose the caps yourself: the
   amounts below are examples. A Voyage account without a payment method also needs
   `--reduced-rate-limits`.

   ```sh
   npm run ingest
   npm run budget -- create --name embeddings --cap-usd 0.20
   npm run ingest -- --yes --max-usd 0.20 --budget embeddings
   npm run budget -- create --name demo --cap-usd 1.00
   ```

4. Check that it's ready, then open <http://localhost:3000>.

   ```sh
   npm run health
   npm run dev
   ```

Three questions show the main paths: "What index type does CREATE INDEX use by default?" is
factual, "How do I build an index without blocking writes to the table?" asks for a procedure,
and "What port does Redis listen on by default?" is outside the manual, so it should be refused.
Select a citation to read the passage behind it.

## What this snapshot contains

This repository is a curated public snapshot of a private project.

| Path                                                        | Contents                                                                                              |
| ----------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `src/app`, `src/lib/api`                                    | The Next.js question form and the ask and health routes                                               |
| `src/lib/ingest`, `retrieval`, `answer`, `citations`, `llm` | Chunking, hybrid and vector retrieval, the answer protocols, citation validation and provider clients |
| `src/lib/cost`                                              | The spend guard, Postgres ledger, list prices and request quotas                                      |
| `src/lib/eval`, `scripts/`                                  | The evaluation harness, AI judge, CI gate comparison and command-line tools                           |
| `src/experimental`                                          | The agentic retrieval prototype, which the app doesn't use                                            |
| `tests/`                                                    | Unit and integration tests with fake providers and PostgreSQL documentation fixtures                  |
| `db/`, `deploy/`, `Dockerfile`                              | Migrations, the Compose stack behind Caddy, backup and restore scripts, and the app and tools images  |
| `docs/`                                                     | The architecture and deployment notes                                                                 |
| `evidence/`                                                 | The aggregate development metrics above, with their private sources                                   |

Not included: the evaluation dataset, labels, AI-review material, per-item results and run
records, held-out results, the paid hosted-gate workflow and its stage scripts, the script for
the declined agentic retrieval comparison, internal design and operations documents, and the
tests that need those private files. The evaluation commands need that private data to run. Code
comments cite the private design documents (`SPEC`, `M4-PLAN`, `M5-*`), which
[the architecture notes](docs/ARCHITECTURE.md) summarize.

## License

[MIT](LICENSE) © 2026 Aditya Rana. The PostgreSQL documentation excerpts and the generated key
word list keep the PostgreSQL License, and the container images are not published. See
[third-party notices](THIRD_PARTY_NOTICES.md).
