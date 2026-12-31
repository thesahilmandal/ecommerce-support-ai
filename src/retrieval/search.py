import platform
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from pgvector.psycopg import register_vector
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from src.core.db import get_connection
from src.retrieval.ingest import EMBEDDING_MODEL_NAME, embed_query, get_embedding_model

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L2-v2"
DEFAULT_DENSE_TOP_K = 15
DEFAULT_LEXICAL_TOP_K = 15
DEFAULT_RRF_K = 60
DEFAULT_RRF_POOL_SIZE = 12
DEFAULT_FINAL_TOP_K = 3
DEFAULT_REFUSAL_THRESHOLD = -5.5
RERANKER_MAX_LENGTH = 256
RERANKER_MICRO_BATCH_SIZE = 4

_RELAXED_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[.,][0-9]+)?")
_BOOLEAN_OPERATORS = frozenset({"and", "or", "not"})
_STAGE_A_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="retrieval-stage-a")


@dataclass(frozen=True)
class _CandidateChunk:
    chunk_id: str
    section_id: str
    section_title: str
    category: str
    content: str


class RetrievedPolicyChunk(BaseModel):
    """Single reranked policy chunk with full provenance for citation and audit logs."""

    chunk_id: str
    section_id: str
    section_title: str
    category: str
    content: str
    dense_rank: int | None = None
    lexical_rank: int | None = None
    rrf_score: float
    rerank_score: float


class PolicySearchResult(BaseModel):
    """Structured output of the 3-stage Hybrid Search + Reranker + Refusal Gate pipeline."""

    query: str
    passed_refusal_gate: bool
    top_rerank_score: float | None = None
    refusal_threshold: float
    latency_ms: float = Field(ge=0.0)
    dense_candidates: int = Field(ge=0)
    lexical_candidates: int = Field(ge=0)
    rrf_pool_size: int = Field(ge=0)
    results: list[RetrievedPolicyChunk]


class OnnxCrossEncoder:
    """Fast CPU INT8 ONNX Runtime wrapper for MS-MARCO MiniLM cross-encoder reranking."""

    def __init__(
        self,
        model_name: str = RERANKER_MODEL_NAME,
        max_length: int = RERANKER_MAX_LENGTH,
        micro_batch_size: int = RERANKER_MICRO_BATCH_SIZE,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.micro_batch_size = micro_batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        arch = platform.machine().lower()
        onnx_file = (
            "onnx/model_qint8_arm64.onnx"
            if arch in {"arm64", "aarch64"}
            else "onnx/model_quint8_avx2.onnx"
        )
        model_path = hf_hub_download(repo_id=model_name, filename=onnx_file)

        ort.set_default_logger_severity(3)
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess_options.log_severity_level = 3
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Compute relevance logits using length-sorted micro-batches and restore original order."""
        if not pairs:
            return []

        order = sorted(range(len(pairs)), key=lambda idx: len(pairs[idx][1]))
        ordered_pairs = [pairs[idx] for idx in order]
        restored_scores = [0.0] * len(pairs)

        for start in range(0, len(ordered_pairs), self.micro_batch_size):
            batch = ordered_pairs[start : start + self.micro_batch_size]
            encoded = self.tokenizer(
                [q for q, _ in batch],
                [p for _, p in batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            ort_inputs = {
                name: np.asarray(encoded[name], dtype=np.int64)
                for name in self.input_names
                if name in encoded
            }
            logits = self.session.run(None, ort_inputs)[0]
            batch_scores = [float(val) for val in np.asarray(logits).reshape(-1)]

            for offset, score in enumerate(batch_scores):
                restored_scores[order[start + offset]] = score

        return restored_scores


@lru_cache(maxsize=2)
def _load_cached_reranker(model_name: str) -> OnnxCrossEncoder:
    return OnnxCrossEncoder(model_name=model_name)


def get_reranker_model(model_name: str = RERANKER_MODEL_NAME) -> OnnxCrossEncoder:
    """Return the cached INT8 ONNX cross-encoder reranker (single cache key)."""
    return _load_cached_reranker(model_name)


def warmup_retrieval_models(
    *,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
    reranker_model_name: str = RERANKER_MODEL_NAME,
) -> None:
    """Preload both models and run tiny warm-up passes so steady-state CPU latency stays low."""
    get_embedding_model(embedding_model_name)
    reranker = get_reranker_model(reranker_model_name)
    embed_query("warmup policy query", model_name=embedding_model_name)
    sample_passage = " ".join(["policy"] * 120)
    reranker.score_pairs([("warmup policy query", sample_passage)] * RERANKER_MICRO_BATCH_SIZE)


def _build_relaxed_or_query(query: str) -> str:
    """Build a safe websearch OR query from content tokens to prevent 0-row lexical collapse."""
    seen: set[str] = set()
    tokens: list[str] = []
    for raw in _RELAXED_TOKEN_RE.findall(query):
        lowered = raw.lower()
        if lowered in _BOOLEAN_OPERATORS:
            continue
        if len(raw) < 2 and not raw.isdigit():
            continue
        if lowered not in seen:
            seen.add(lowered)
            tokens.append(raw)
    return " OR ".join(tokens)


def _dense_retrieve(
    query: str,
    *,
    top_k: int,
    database_url: str | None,
    embedding_model_name: str,
) -> list[_CandidateChunk]:
    """Stage A1: Compute BGE query embedding and fetch top-K chunks by cosine distance."""
    query_vec = embed_query(query, model_name=embedding_model_name)

    with get_connection(database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_id, section_id, section_title, category, content
                FROM policy_chunks
                ORDER BY embedding <=> %s ASC, chunk_id ASC
                LIMIT %s;
                """,
                (query_vec, top_k),
            )
            rows = cur.fetchall()

    return [
        _CandidateChunk(
            chunk_id=str(row[0]),
            section_id=str(row[1]),
            section_title=str(row[2]),
            category=str(row[3]),
            content=str(row[4]),
        )
        for row in rows
    ]


def _lexical_retrieve(
    query: str,
    *,
    top_k: int,
    database_url: str | None,
) -> list[_CandidateChunk]:
    """Stage A2: Fetch top-K chunks via Postgres websearch_to_tsquery + ts_rank_cd."""
    candidates: list[_CandidateChunk] = []
    seen_ids: set[str] = set()

    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            # Pass 1: Strict websearch_to_tsquery (high precision for exact terms/numbers)
            cur.execute(
                """
                SELECT
                    chunk_id,
                    section_id,
                    section_title,
                    category,
                    content,
                    ts_rank_cd(search_tsv, q) AS rank_score
                FROM policy_chunks, websearch_to_tsquery('english', %s) AS q
                WHERE search_tsv @@ q
                ORDER BY rank_score DESC, chunk_id ASC
                LIMIT %s;
                """,
                (query, top_k),
            )
            for row in cur.fetchall():
                cid = str(row[0])
                seen_ids.add(cid)
                candidates.append(
                    _CandidateChunk(
                        chunk_id=cid,
                        section_id=str(row[1]),
                        section_title=str(row[2]),
                        category=str(row[3]),
                        content=str(row[4]),
                    )
                )

            # Pass 2: Relaxed OR fallback only if strict AND returned fewer than top_k hits
            remaining = top_k - len(candidates)
            if remaining > 0:
                relaxed = _build_relaxed_or_query(query)
                if relaxed:
                    cur.execute(
                        """
                        SELECT
                            chunk_id,
                            section_id,
                            section_title,
                            category,
                            content,
                            ts_rank_cd(search_tsv, q) AS rank_score
                        FROM policy_chunks, websearch_to_tsquery('english', %s) AS q
                        WHERE search_tsv @@ q
                        ORDER BY rank_score DESC, chunk_id ASC
                        LIMIT %s;
                        """,
                        (relaxed, top_k),
                    )
                    for row in cur.fetchall():
                        cid = str(row[0])
                        if cid in seen_ids:
                            continue
                        seen_ids.add(cid)
                        candidates.append(
                            _CandidateChunk(
                                chunk_id=cid,
                                section_id=str(row[1]),
                                section_title=str(row[2]),
                                category=str(row[3]),
                                content=str(row[4]),
                            )
                        )
                        if len(candidates) >= top_k:
                            break

    return candidates


def fuse_with_rrf(
    dense_hits: list[_CandidateChunk],
    lexical_hits: list[_CandidateChunk],
    *,
    rrf_k: int = DEFAULT_RRF_K,
    pool_size: int = DEFAULT_RRF_POOL_SIZE,
) -> list[tuple[_CandidateChunk, int | None, int | None, float]]:
    """Stage B: Merge dense and lexical ranked lists with Reciprocal Rank Fusion (1/(k+rank))."""
    by_id: dict[str, _CandidateChunk] = {}
    dense_ranks: dict[str, int] = {}
    lexical_ranks: dict[str, int] = {}
    scores: dict[str, float] = {}

    for rank, chunk in enumerate(dense_hits, start=1):
        by_id[chunk.chunk_id] = chunk
        dense_ranks[chunk.chunk_id] = rank
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (1.0 / (rrf_k + rank))

    for rank, chunk in enumerate(lexical_hits, start=1):
        by_id[chunk.chunk_id] = chunk
        lexical_ranks[chunk.chunk_id] = rank
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (1.0 / (rrf_k + rank))

    ordered_ids = sorted(
        scores.keys(),
        key=lambda cid: (
            -scores[cid],
            min(dense_ranks.get(cid, 10_000), lexical_ranks.get(cid, 10_000)),
            cid,
        ),
    )[:pool_size]

    return [
        (
            by_id[cid],
            dense_ranks.get(cid),
            lexical_ranks.get(cid),
            scores[cid],
        )
        for cid in ordered_ids
    ]


def search_policies(
    query: str,
    *,
    top_k: int = DEFAULT_FINAL_TOP_K,
    dense_top_k: int = DEFAULT_DENSE_TOP_K,
    lexical_top_k: int = DEFAULT_LEXICAL_TOP_K,
    rrf_k: int = DEFAULT_RRF_K,
    rrf_pool_size: int = DEFAULT_RRF_POOL_SIZE,
    refusal_threshold: float = DEFAULT_REFUSAL_THRESHOLD,
    database_url: str | None = None,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
    reranker_model_name: str = RERANKER_MODEL_NAME,
) -> PolicySearchResult:
    """Execute 3-stage Hybrid Search (Dense + FTS -> RRF -> INT8 Cross-Encoder + Refusal Gate)."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Policy search query cannot be empty.")
    if top_k < 1 or top_k > 10:
        raise ValueError("top_k must be between 1 and 10.")

    started = time.perf_counter()

    # Stage A: Run dense (embed + pgvector) and lexical (Postgres FTS) concurrently
    dense_future = _STAGE_A_EXECUTOR.submit(
        _dense_retrieve,
        cleaned_query,
        top_k=dense_top_k,
        database_url=database_url,
        embedding_model_name=embedding_model_name,
    )
    lexical_future = _STAGE_A_EXECUTOR.submit(
        _lexical_retrieve,
        cleaned_query,
        top_k=lexical_top_k,
        database_url=database_url,
    )
    dense_hits = dense_future.result()
    lexical_hits = lexical_future.result()

    # Stage B: Reciprocal Rank Fusion into unified candidate pool
    fused_pool = fuse_with_rrf(
        dense_hits,
        lexical_hits,
        rrf_k=rrf_k,
        pool_size=rrf_pool_size,
    )

    if not fused_pool:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return PolicySearchResult(
            query=cleaned_query,
            passed_refusal_gate=False,
            top_rerank_score=None,
            refusal_threshold=refusal_threshold,
            latency_ms=round(elapsed_ms, 2),
            dense_candidates=len(dense_hits),
            lexical_candidates=len(lexical_hits),
            rrf_pool_size=0,
            results=[],
        )

    # Stage C: INT8 ONNX Cross-Encoder reranking + Refusal Gate
    reranker = get_reranker_model(reranker_model_name)
    pairs = [(cleaned_query, candidate.content) for candidate, _, _, _ in fused_pool]
    raw_scores = reranker.score_pairs(pairs)

    scored_chunks = [
        RetrievedPolicyChunk(
            chunk_id=candidate.chunk_id,
            section_id=candidate.section_id,
            section_title=candidate.section_title,
            category=candidate.category,
            content=candidate.content,
            dense_rank=dense_rank,
            lexical_rank=lexical_rank,
            rrf_score=round(rrf_score, 6),
            rerank_score=round(float(rerank_score), 4),
        )
        for (candidate, dense_rank, lexical_rank, rrf_score), rerank_score in zip(
            fused_pool,
            raw_scores,
            strict=True,
        )
    ]
    scored_chunks.sort(key=lambda item: (-item.rerank_score, -item.rrf_score, item.chunk_id))
    # Prefer distinct policy sections in top_k so duplicate chunks from one section
    # do not crowd out other relevant sections; backfill only if fewer than top_k exist.
    seen_sections: set[str] = set()
    final_results: list[RetrievedPolicyChunk] = []
    overflow: list[RetrievedPolicyChunk] = []
    for chunk in scored_chunks:
        if chunk.section_id not in seen_sections:
            seen_sections.add(chunk.section_id)
            final_results.append(chunk)
        else:
            overflow.append(chunk)
        if len(final_results) >= top_k:
            break
    if len(final_results) < top_k:
        final_results.extend(overflow[: top_k - len(final_results)])

    top_score = final_results[0].rerank_score if final_results else None
    passed_gate = top_score is not None and top_score >= refusal_threshold
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    return PolicySearchResult(
        query=cleaned_query,
        passed_refusal_gate=passed_gate,
        top_rerank_score=top_score,
        refusal_threshold=refusal_threshold,
        latency_ms=round(elapsed_ms, 2),
        dense_candidates=len(dense_hits),
        lexical_candidates=len(lexical_hits),
        rrf_pool_size=len(fused_pool),
        results=final_results,
    )
