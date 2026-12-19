-- Spending caps that must hold across processes and restarts, such as the approved M3 Opus
-- development budget. Amounts are whole micro-dollars (1e-6 USD), like the in-memory guard.
CREATE TABLE spend_budgets (
  name            text PRIMARY KEY,
  cap_micros      bigint NOT NULL CHECK (cap_micros >= 0),
  spent_micros    bigint NOT NULL DEFAULT 0,
  reserved_micros bigint NOT NULL DEFAULT 0,
  stopped_reason  text,                 -- set when a call cost more than it reserved
  created_at      timestamptz NOT NULL DEFAULT now()
);

-- One row per reservation. If a process dies between reserving and settling, its row stays
-- 'reserved' and keeps counting against the budget: conservative, and visible in
-- `npm run budget -- status`.
CREATE TABLE spend_events (
  id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  budget          text NOT NULL REFERENCES spend_budgets (name),
  label           text NOT NULL,
  reserved_micros bigint NOT NULL,
  actual_micros   bigint,
  status          text NOT NULL DEFAULT 'reserved' CHECK (status IN ('reserved', 'settled')),
  created_at      timestamptz NOT NULL DEFAULT now(),
  settled_at      timestamptz
);
