-- Migration 002: Policy corpus storage for Hybrid Search (pgvector HNSW + Full-Text GIN)

CREATE TABLE IF NOT EXISTS policy_chunks (
    chunk_id VARCHAR(64) PRIMARY KEY,
    section_id VARCHAR(32) NOT NULL,
    section_title VARCHAR(200) NOT NULL,
    category VARCHAR(64) NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    token_count INTEGER NOT NULL CHECK (token_count > 0),
    content TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    search_tsv TSVECTOR GENERATED ALWAYS AS (
        setweight(
            to_tsvector('english', coalesce(section_id, '') || ' ' || coalesce(section_title, '')),
            'A'
        ) ||
        setweight(to_tsvector('english', coalesce(category, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(content, '')), 'C')
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- HNSW index for fast approximate cosine similarity search (384-dim BAAI/bge-small-en-v1.5)
CREATE INDEX IF NOT EXISTS idx_policy_chunks_embedding_hnsw
    ON policy_chunks
    USING hnsw (embedding vector_cosine_ops);

-- GIN index for fast PostgreSQL full-text search (websearch_to_tsquery + ts_rank_cd)
CREATE INDEX IF NOT EXISTS idx_policy_chunks_search_tsv_gin
    ON policy_chunks
    USING gin (search_tsv);

-- Lookup index for section-level inspection and clean upserts
CREATE INDEX IF NOT EXISTS idx_policy_chunks_section_id
    ON policy_chunks (section_id);
