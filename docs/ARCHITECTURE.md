# Architecture

The project answers PostgreSQL 18 questions from retrieved documentation. Its main engineering
decision is to buffer model output until the server can enforce a per-sentence citation contract.
M5 is paused and not accepted, and independent human validation is incomplete.
[README](../README.md) · [Deployment](DEPLOYMENT.md)

```mermaid
flowchart LR
    Docs["Pinned PostgreSQL docs"] --> Ingest["Extract, chunk, and embed"]
    Ingest --> DB[("Postgres with pgvector")]
    UI["Next.js question form"] --> API["Ask route: size, question and rate limits"]
    API --> Retrieve["Embed question and retrieve passages"]
    Retrieve <--> DB
    Retrieve --> Model["Claude structured answer or refusal"]
    Model --> Validate["Buffer, render and validate source IDs"]
    Retrieve -. "SSE: progress and sources" .-> UI
    Validate == "SSE: validated answer or refusal" ==> UI
    Ledger["Postgres spend ledger"] -- "reserve, then settle" --> Retrieve
    Ledger -- "reserve, then settle" --> Model
    Eval["Dev eval with an AI judge"] --> Gate["GitHub Actions gate"]
    Eval -. Reuses answer path .-> Validate
```

## Request path

1. **API.** The route reads at most 16 KiB of body, counted as it arrives, then validates the
   question and checks rate limits before touching a provider.
   SSE emits progress and sources while the answer is buffered, then the answer or refusal and a
   final metrics frame. [Ask handler](../src/lib/api/ask.ts) · [Event types](../src/lib/api/events.ts)
2. **Retrieval.** A pinned manifest fixes the corpus pages. Chunks keep their provenance and
   embedding space, and pgvector runs HNSW cosine search. The selected mode is
   vector-only. The hybrid arm applies reciprocal rank fusion to vector and text ranks. [Corpus manifest](../corpus/manifest.json) · [Retrieval](../src/lib/retrieval/search.ts) · [Rank fusion](../src/lib/retrieval/rrf.ts)
3. **Validation boundary.** The model chooses source IDs in structured units. The server renders
   those units, checks the cited IDs against the offered passages, and substitutes a refusal on
   failure. Whether a passage actually supports a claim is a separate, evaluation-time judgment.
   [Protocol](../src/lib/answer/protocol.ts) · [Citation check](../src/lib/citations/validate.ts)
4. **Spending.** A transaction locks the budget row and reserves the estimated cost before
   dispatch, then settles reported usage. An overrun stops new calls, while a call already in
   flight can finish. The estimate can differ from what a provider bills, so the ledger controls
   what the app starts and doesn't guarantee a bill. [Ledger](../src/lib/cost/ledger.ts) · [Spend guard](../src/lib/cost/spend-guard.ts)

### Selected configuration

[`deploy/app.env.example`](../deploy/app.env.example) holds these settings; the candidate pool,
the sentence policy and the embedding size are set in code.

| Setting    | Value                                                                            |
| ---------- | -------------------------------------------------------------------------------- |
| Embeddings | Voyage `voyage-4`, 1024 dimensions                                               |
| Retrieval  | Vector-only, 40 candidates, best 8 passages                                      |
| Answers    | Claude Haiku 5.5 at medium effort, with no fallback model                        |
| Protocol   | `answer-units-1` structured output, checked sentence by sentence (`sentences-1`) |

### Refusals and their limits

A refusal has one of four recorded reasons: the model found no support in the passages, the reply
failed validation, retrieval found nothing, or the model declined. Validation is strict on
purpose, so it sometimes withholds a good answer. For example, `sentences-1` can read an operator
such as `?` outside code formatting as the end of a sentence. The
[decoder tests](../tests/unit/decoder-boundaries.test.ts) record these cases. An answer that
passes can still be wrong: its citations point at retrieved passages, and nothing at request time
checks that the passages support it.

### Two corrected bugs

- **Connection-pool deadlock.** The pool has five connections. A request used to hold one from
  start to finish, while its budget reservation waited for another from the same pool. Five
  questions at once could take every connection, and then none could finish; the request's
  deadline didn't end that wait either. Retrieval now borrows a connection for each read, so none
  is held during a provider call. Only the ledger's and the quota's transactions keep one, each
  until it commits. The pool size is unchanged.
  [Dependencies](../src/lib/api/deps.ts) · [Regression test](../tests/unit/ask-deps-pool.test.ts)
- **Request size limit.** The 16 KiB limit relied on `Content-Length`, so a request that left it
  out or understated it could have a larger body buffered. The server now counts the bytes it
  receives, stops at the limit, and answers without waiting for the sender.
  [Ask handler](../src/lib/api/ask.ts) · [Regression test](../tests/unit/ask-body-limit.test.ts)

The first fix changed one error: when the database can't be reached, the client now gets
`database_error` instead of `internal_error`, and the log records that the request counted $0.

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
  baseline's run-to-run standard deviation. A run that can't be compared fails: one with another
  dataset, judge, verdict parser or named configuration, with items missing or unjudged, or with
  no recorded execution identity. A changed pipeline, such as a new prompt or model, can be
  compared: the gate lists what changed and measures it like any other run.
  [Gate](../src/lib/eval/gate.ts) · [Run identity](../src/lib/eval/identity.ts)
- **Known limit of the forged-ID count.** The gate also fails a run if a served answer contains the
  ID of a passage that wasn't offered. The count includes an ID inside code, as in `a[S9]`, where
  it isn't a citation. That error can withhold a pass but never grant one, and both gate runs in
  the [published metrics](../evidence/development-metrics.json) counted none.
  [Tests](../tests/unit/served-forged-ids.test.ts)
- **Paid-run controls.** A paid gate run is authorized for one commit and stage, with call
  ceilings, a credit floor and a ledger reservation, and settles from a receipt. The hosted
  workflow that runs it stays private. [Authorization and receipts](../src/lib/eval/gate-run.ts)

## Agentic retrieval experiment (not adopted)

[`src/experimental/agentic`](../src/experimental/agentic/agent.ts) holds the prototype from
milestone M7. Nothing in the app imports it and no setting turns it on. It has run only offline,
with fake providers and synthetic passages.

- **How it works.** After the usual search, Claude Haiku 5.5 either finishes or asks for one or two
  more searches through its only tool, `search_docs`. The first search's best four passages always
  stay, and each later search can add two. The answer then goes through the app's own prompt,
  citation check and refusals.
- **Limits.** Code enforces them, whatever the model replies: three searches, two decisions, a
  ceiling on each kind of provider call, and eight final passages. An unknown tool or a malformed
  reply ends the searching. [Limits](../src/experimental/agentic/search-docs.ts) · [Call ceilings](../src/experimental/agentic/ceilings.ts)
- **Decision.** The specification keeps agentic retrieval only if an evaluation shows a gain. The
  success criteria proposed for a paid comparison, set before this check, include a sign test at
  p < 0.05, which needs at least six improved questions. In the recorded development baseline,
  vector-only search already finds every expected source for 55 of the 60 answerable questions.
  Against that baseline at most five could improve, so the comparison couldn't have met those
  criteria. It was declined, its script isn't published, and the prototype stays out of the app.
  [Criteria](../src/experimental/agentic/comparison.ts) · [Source of the count](../evidence/development-metrics.json)
- **What this doesn't show.** The conclusion holds only for that recorded baseline and those
  proposed criteria. Other questions, another baseline or other criteria could give a different
  one, and none of this is evidence that agentic retrieval brings no gain. Its effect on real
  retrieval, answers, latency and cost is unmeasured.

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
streamed refusals through Caddy, rate limiting, backup, restore and redeploy. It then ran on a
temporary AWS instance, which has since been torn down. [Deployment](DEPLOYMENT.md) covers what
was checked there and how to run the stack.
[Compose stack](../deploy/compose.yaml) · [Caddy](../deploy/Caddyfile) · [Dockerfile](../Dockerfile)

## Design documents cited in code

Code comments cite the private specification (`SPEC §n`) and milestone plans (`M4-PLAN`,
`M5-CONTROL`, `M5-CANDIDATE`), and the decoder and forged-ID tests label cases with private review
numbers (`T4` to `T14`). This page summarizes the parts the public code needs.
