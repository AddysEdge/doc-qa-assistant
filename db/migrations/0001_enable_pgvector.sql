-- pgvector adds the `vector` column type and the distance operators used for similarity search
-- (<-> Euclidean, <=> cosine, <#> negative inner product). The chunks table arrives in 0002,
-- once the embedding model (and therefore the vector size) is chosen.
CREATE EXTENSION IF NOT EXISTS vector;
