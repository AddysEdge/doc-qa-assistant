# Architecture

The project answers PostgreSQL 18 questions from retrieved documentation. Its main engineering
decision is to buffer model output until the server can enforce a per-sentence citation contract.
M5 is incomplete, independent human validation is incomplete, and AWS deployment with live HTTPS
is pending. [README](../README.md)

```mermaid
flowchart LR
    Docs["Pinned PostgreSQL docs"] --> Ingest["Extract, chunk, and embed"]
    Ingest --> DB["Postgres with pgvector"]
    UI["Next.js question form"] --> API["Ask route"]
    API --> Retrieve["Embed question and retrieve passages"]
    Retrieve --> DB
    Retrieve --> Model["Claude structured answer or refusal"]
    Model --> Validate["Render and validate source IDs"]
    Validate --> UI
    Ledger["Postgres spend ledger"] --> Retrieve
    Ledger --> Model
    Eval["Dev eval with an AI judge"] --> Gate["GitHub Actions gate"]
    Eval -. Reuses answer path .-> Validate
```

## Request path

1. **API.** The route validates the request and checks rate limits before touching a provider.
   SSE emits progress and sources while the answer is buffered, then the answer or refusal and a
   final metrics frame. [Ask handler](../src/lib/api/ask.ts) · [Event types](../src/lib/api/events.ts)
2. **Retrieval.** A pinned manifest fixes the corpus pages. Chunks keep their provenance and
   embedding space, and pgvector runs HNSW cosine search. The hybrid arm applies reciprocal rank
   fusion to vector and text ranks. [Corpus manifest](../corpus/manifest.json) · [Retrieval](../src/lib/retrieval/search.ts) · [Rank fusion](../src/lib/retrieval/rrf.ts)
3. **Validation boundary.** The model chooses source IDs in structured units. The server renders
   those units, checks the cited IDs against the offered passages, and substitutes a refusal on
   failure. Whether a passage actually supports a claim is a separate, evaluation-time judgment.
   [Protocol](../src/lib/answer/protocol.ts) · [Citation check](../src/lib/citations/validate.ts)
4. **Spending.** A transaction locks the budget row and reserves the estimated cost before
   dispatch, then settles reported usage. An overrun stops new calls, while a call already in
   flight can finish. [Ledger](../src/lib/cost/ledger.ts) · [Spend guard](../src/lib/cost/spend-guard.ts)

## Evaluation and CI gate design

The evaluation data and its results are private and not part of this snapshot. The code shows
the design:

- **Dataset rules.** Items carry expected key points, quoted evidence and gold sources, with
  development and held-out splits and a fixed development smoke set. A lock file pins the
  dataset by hash. [Dataset rules](../src/lib/eval/dataset.ts)
- **AI judge.** Claude Sonnet 5.5 grades correctness and citation support against a
  provider-enforced verdict schema. Results are labeled AI-reviewed, not human-validated.
  [Judge](../src/lib/eval/judge.ts) · [Verdict schema](../src/lib/eval/verdict-schema.ts)
- **Gate comparison.** A smoke run is compared with a committed baseline on correctness,
  citation support, forged-ID rate, validation-failure rate, answer and retrieval p95 latency,
  and cost per query. Each row allows whichever is larger: a fixed allowance or a multiple of the
  baseline's run-to-run standard deviation. A run with a different dataset, judge or execution
  identity fails as incomparable; it never passes. [Gate](../src/lib/eval/gate.ts) · [Run identity](../src/lib/eval/identity.ts)
- **Paid-run controls.** A paid gate run is authorized for one commit and stage, with call
  ceilings, a credit floor and a ledger reservation, and settles from a receipt. The hosted
  workflow that runs it stays private. [Authorization and receipts](../src/lib/eval/gate-run.ts)

## Deployment design

One small Linux host runs Docker Compose. Only Caddy publishes ports; the app and database stay
on the internal network. The images build from the `Dockerfile` targets `app` and `tools`.

| Service | Role                                                                                    |
| ------- | --------------------------------------------------------------------------------------- |
| `caddy` | The only published ports (80, 443). Automatic HTTPS. Sets `X-Client-IP` from the peer   |
| `app`   | Next.js standalone server on port 3000, internal only. Runs as the `node` user          |
| `db`    | Postgres + pgvector, internal only, on the `pgdata` volume                              |
| `tools` | One-off jobs (`npm run db:migrate`, `budget`, `quota`, `health`); never started by `up` |

The stack passed a local rehearsal with dummy keys and no provider calls: migrations, health,
streamed refusals through Caddy, rate limiting, backup, restore and redeploy. AWS provisioning,
a trusted HTTPS certificate on a real host, and live answered traffic are pending.
[Compose stack](../deploy/compose.yaml) · [Caddy](../deploy/Caddyfile) · [Dockerfile](../Dockerfile)

## Design documents cited in code

Code comments cite the private specification (`SPEC §n`) and milestone plans (`M4-PLAN`,
`M5-CONTROL`, `M5-CANDIDATE`). This page summarizes the parts the public code needs.
