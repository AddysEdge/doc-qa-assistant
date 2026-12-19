-- The evaluation harness (SPEC §5): resumable runs and the query-embedding cache.

-- One row per run: a config repeated once. `identity` names everything that affects its answers
-- (dataset lock, corpus, config, prompt, answer model and settings, repetition); `id` is its hash,
-- so a resumed run can only continue under the same identity.
CREATE TABLE eval_runs (
  id         text PRIMARY KEY,
  identity   jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

-- Per-item checkpoints. A 'done' answer is never replaced; an 'error' one is retried on resume.
CREATE TABLE eval_answers (
  run_id     text NOT NULL REFERENCES eval_runs (id),
  item_id    text NOT NULL,
  status     text NOT NULL CHECK (status IN ('done', 'error')),
  result     jsonb NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (run_id, item_id)
);

-- Judge verdicts, keyed by the judge's own identity (model, settings, rubric), so a revised
-- rubric judges the same answers again without touching the old verdicts.
CREATE TABLE eval_judgments (
  run_id     text NOT NULL,
  item_id    text NOT NULL,
  judge_id   text NOT NULL,
  status     text NOT NULL CHECK (status IN ('done', 'error')),
  result     jsonb NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (run_id, item_id, judge_id)
);

-- Query embeddings, reused across runs and experiments. Same identity rule as chunk embeddings:
-- reused only for the same text, model, dimensions and input type.
CREATE TABLE query_embeddings (
  content_hash text NOT NULL,
  model        text NOT NULL,
  dims         integer NOT NULL,
  input_type   text NOT NULL,
  embedding    real[] NOT NULL,
  created_at   timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (content_hash, model, dims, input_type)
);
