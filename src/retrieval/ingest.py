from functools import lru_cache
from pathlib import Path

import numpy as np
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from src.core.db import close_pool, get_transaction
from src.retrieval.chunker import load_and_chunk_policy

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load and cache the local CPU embedding model once per process."""
    return SentenceTransformer(model_name, device="cpu")


def embed_texts(
    texts: list[str],
    *,
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = 16,
) -> np.ndarray:
    """Compute L2-normalized 384-dim float32 embeddings on CPU."""
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    model = get_embedding_model(model_name)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.shape != (len(texts), EMBEDDING_DIM):
        raise ValueError(
            f"Expected embedding shape {(len(texts), EMBEDDING_DIM)}, got {arr.shape}."
        )
    return arr


def embed_query(
    query: str,
    *,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> np.ndarray:
    """Embed a single user search query with the BGE retrieval instruction prefix."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Search query cannot be empty.")

    prefixed = f"{BGE_QUERY_PREFIX}{cleaned}"
    return embed_texts([prefixed], model_name=model_name, batch_size=1)[0]


def ingest_policy_chunks(
    policy_path: Path | None = None,
    *,
    database_url: str | None = None,
    model_name: str = EMBEDDING_MODEL_NAME,
    max_tokens: int = 300,
    overlap_tokens: int = 45,
) -> dict[str, int]:
    """Chunk the policy manual, compute local CPU embeddings, and upsert into Postgres."""
    chunks = load_and_chunk_policy(
        policy_path,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )
    if not chunks:
        raise ValueError("No policy chunks were produced from the policy document.")

    embeddings = embed_texts(
        [chunk.content for chunk in chunks],
        model_name=model_name,
    )
    chunk_ids = [chunk.chunk_id for chunk in chunks]

    with get_transaction(database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                cur.execute(
                    """
                    INSERT INTO policy_chunks (
                        chunk_id,
                        section_id,
                        section_title,
                        category,
                        chunk_index,
                        token_count,
                        content,
                        embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        section_id = EXCLUDED.section_id,
                        section_title = EXCLUDED.section_title,
                        category = EXCLUDED.category,
                        chunk_index = EXCLUDED.chunk_index,
                        token_count = EXCLUDED.token_count,
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding,
                        updated_at = NOW();
                    """,
                    (
                        chunk.chunk_id,
                        chunk.section_id,
                        chunk.section_title,
                        chunk.category,
                        chunk.chunk_index,
                        chunk.token_count,
                        chunk.content,
                        embedding,
                    ),
                )

            cur.execute(
                "DELETE FROM policy_chunks WHERE NOT (chunk_id = ANY(%s));",
                (chunk_ids,),
            )
            stale_deleted = cur.rowcount

            cur.execute(
                """
                SELECT COUNT(*), COUNT(DISTINCT section_id)
                FROM policy_chunks;
                """
            )
            row = cur.fetchone()

    assert row is not None
    return {
        "chunks_ingested": len(chunks),
        "total_rows": int(row[0]),
        "sections_indexed": int(row[1]),
        "stale_deleted": max(0, int(stale_deleted)),
    }


if __name__ == "__main__":
    summary = ingest_policy_chunks()
    print(f"Policy ingestion complete: {summary}")
    close_pool()
