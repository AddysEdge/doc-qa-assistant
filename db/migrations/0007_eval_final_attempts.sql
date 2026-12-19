-- The final test evaluation (docs/M4-PLAN.md §3, Phase F): every attempt on the holdout, in order.
-- The holdout is the frozen test split's hash (the lock's testHash), so a changed config, model or
-- run id doesn't make a new holdout. An attempt is never deleted or renumbered; a second one needs
-- a recorded reason and runs with fresh answers under its own run id.
CREATE TABLE eval_final_attempts (
  holdout          text        NOT NULL,
  attempt          integer     NOT NULL CHECK (attempt >= 1),
  run_id           text        NOT NULL UNIQUE,
  -- The selected execution identity and judge the attempt runs, and the selection it rests on.
  execution        jsonb       NOT NULL,
  selection_sha256 text        NOT NULL,
  reason           text,
  status           text        NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'complete')),
  results          text,
  started_at       timestamptz NOT NULL DEFAULT now(),
  completed_at     timestamptz,
  PRIMARY KEY (holdout, attempt),
  CHECK (attempt = 1 OR reason IS NOT NULL)
);
