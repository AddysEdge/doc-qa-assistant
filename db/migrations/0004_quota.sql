-- Free-tier request quotas, shared by every process and kept across restarts. Gemini's free tier
-- limits requests per model per day (reset at midnight Pacific) and per minute.

-- One row per request dispatched to a quota group, retries included.
CREATE TABLE quota_dispatches (
  id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  quota_group   text NOT NULL,          -- e.g. 'gemini-3.8-flash'
  pacific_date  date NOT NULL,          -- the provider's day: midnight America/Los_Angeles
  label         text NOT NULL,
  dispatched_at timestamptz NOT NULL
);
CREATE INDEX quota_dispatches_day ON quota_dispatches (quota_group, pacific_date);
CREATE INDEX quota_dispatches_recent ON quota_dispatches (quota_group, dispatched_at DESC);

-- Usage the provider's dashboard showed but this app didn't record (for example M3's live runs,
-- made before this table existed). Only ever added, never subtracted.
CREATE TABLE quota_adjustments (
  id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  quota_group  text NOT NULL,
  pacific_date date NOT NULL,
  requests     integer NOT NULL CHECK (requests > 0),
  note         text NOT NULL,
  created_at   timestamptz NOT NULL DEFAULT now()
);
