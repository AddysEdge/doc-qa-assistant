-- One row per chunk of a documentation section.
-- The embedding_* columns record exactly what produced each vector, so a vector is only reused
-- for an identical (content_hash, model, dimensions, input type) combination.
CREATE TABLE chunks (
  id                   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  corpus               text NOT NULL,        -- 'main', 'eval_fixture' or 'test'
  page                 text NOT NULL,        -- e.g. 'indexes-types.html'
  position             integer NOT NULL,     -- order of the chunk within its page
  doc_url              text NOT NULL,        -- page URL without the anchor
  anchor               text NOT NULL,        -- section id; doc_url || '#' || anchor links to it
  title                text NOT NULL,        -- page title
  heading_path         text[] NOT NULL,      -- e.g. {Index Types, B-Tree}
  context              text NOT NULL,        -- heading line sent to the embedder before content
  content              text NOT NULL,
  content_hash         text NOT NULL,        -- sha256 of the exact text sent to the embedder
  token_count          integer NOT NULL,     -- local o200k count of that text
  embedding            vector(1024) NOT NULL,
  embedding_model      text NOT NULL,
  embedding_dims       integer NOT NULL,
  embedding_input_type text NOT NULL,
  tsv                  tsvector GENERATED ALWAYS AS (to_tsvector('english', context || ' ' || content)) STORED,
  UNIQUE (corpus, page, position)
);

-- Approximate nearest-neighbour search by cosine distance (the <=> operator).
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);

-- Full-text search: GIN indexes every lexeme so `tsv @@ query` doesn't scan the table.
CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv);

-- Finds reusable embeddings during ingestion.
CREATE INDEX chunks_embedding_identity
  ON chunks (content_hash, embedding_model, embedding_dims, embedding_input_type);
