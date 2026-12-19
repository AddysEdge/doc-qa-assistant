-- A judgment is bound to the exact grading input it was made from (the stored answer's
-- sentences, their cited passages, the question and key points). Scoring ignores a judgment whose
-- input hash differs from the stored answer's, and a different input can be judged on its own.
ALTER TABLE eval_judgments ADD COLUMN input_hash text NOT NULL DEFAULT '';
ALTER TABLE eval_judgments DROP CONSTRAINT eval_judgments_pkey;
ALTER TABLE eval_judgments ADD PRIMARY KEY (run_id, item_id, judge_id, input_hash);
ALTER TABLE eval_judgments ALTER COLUMN input_hash DROP DEFAULT;
