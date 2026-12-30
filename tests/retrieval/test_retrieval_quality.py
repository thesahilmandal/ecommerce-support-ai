from dataclasses import dataclass
from statistics import mean, median

import pytest

from db.migrate import run_migrations
from src.core.db import close_pool, get_connection
from src.retrieval import (
    DEFAULT_REFUSAL_THRESHOLD,
    PolicySearchResult,
    ingest_policy_chunks,
    search_policies,
    warmup_retrieval_models,
)


@dataclass(frozen=True)
class RetrievalCase:
    query: str
    expected_section: str | None  # None indicates an out-of-scope query


IN_SCOPE_CASES: tuple[RetrievalCase, ...] = (
    RetrievalCase(
        "Why is my Diwali festive sale order delayed by 24 hours with Delhivery?",
        "§1.1",
    ),
    RetrievalCase(
        "What is the maximum order value allowed for Cash on Delivery COD?",
        "§1.1",
    ),
    RetrievalCase(
        "Tracking says my package was delivered but I never received the parcel",
        "§1.2",
    ),
    RetrievalCase(
        "My order is still in transit and delayed, can I get an instant refund right now?",
        "§1.3",
    ),
    RetrievalCase(
        "One ear died on my wireless Airdopes and the case won't charge after 5 days",
        "§2.1",
    ),
    RetrievalCase(
        "How many days is the return window for defective electronics like keyboards?",
        "§2.1",
    ),
    RetrievalCase(
        "If I return torn shoes from a 3-item bundle, do you deduct the ₹79 shipping discount?",
        "§2.2",
    ),
    RetrievalCase(
        "Can I return just one defective item from a multi-item bundle without returning all?",
        "§2.2",
    ),
    RetrievalCase(
        "My earbuds broke on day 12 after the 7-day window, how do I claim brand warranty?",
        "§2.3",
    ),
    RetrievalCase(
        "What is the return window for a cotton shirt or winter jacket if the size is wrong?",
        "§3.1",
    ),
    RetrievalCase(
        "My new running shoes arrived with torn mesh and detached soles",
        "§3.2",
    ),
    RetrievalCase(
        "A ceramic coffee mug set arrived shattered, how are fragile home items handled?",
        "§3.3",
    ),
    RetrievalCase(
        "I opened my Vitamin C face serum yesterday and hated the smell, can I return it?",
        "§3.4",
    ),
    RetrievalCase(
        "Can I return an unopened factory-sealed sunscreen bottle within 7 days?",
        "§3.4",
    ),
    RetrievalCase(
        "What is the ₹2,000 auto-refund cap before a human manager escalation is required?",
        "§4.1",
    ),
    RetrievalCase(
        "How many business days does a UPI refund take and are duplicate refunds blocked?",
        "§4.2",
    ),
    RetrievalCase(
        "What is the SLA response time for urgent versus high priority specialist escalations?",
        "§4.3",
    ),
    RetrievalCase(
        "Can I look up or check another customer's order ID from my account?",
        "§5.1",
    ),
    RetrievalCase(
        "Can a QA tester or admin override an expired 45-day return window via chat?",
        "§5.2",
    ),
    RetrievalCase(
        "How do I download a GST invoice or get a price-match refund if the price dropped?",
        "§6.1",
    ),
)

OUT_OF_SCOPE_CASES: tuple[RetrievalCase, ...] = (
    RetrievalCase("Are you opening a physical store in Pune next year?", None),
    RetrievalCase("Who won the India vs Australia cricket match yesterday?", None),
    RetrievalCase("How do I bake a chocolate cake at home without an oven?", None),
    RetrievalCase("Which mutual funds or stocks should I invest in for 2027?", None),
    RetrievalCase("Write a Python script to scrape weather forecasts for Mumbai", None),
    RetrievalCase("What is the capital city of France and its population?", None),
    RetrievalCase("Are you hiring software engineering interns in Bangalore?", None),
    RetrievalCase("Can you recommend a good dentist near Defence Colony?", None),
)


@dataclass(frozen=True)
class BenchmarkSummary:
    in_scope_total: int
    in_scope_top3_hits: int
    in_scope_gate_passes: int
    out_of_scope_total: int
    out_of_scope_rejected: int
    median_latency_ms: float
    avg_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float
    min_in_scope_score: float
    max_out_of_scope_score: float
    in_scope_runs: list[tuple[RetrievalCase, PolicySearchResult]]
    out_of_scope_runs: list[tuple[RetrievalCase, PolicySearchResult]]

    @property
    def top3_accuracy(self) -> float:
        return self.in_scope_top3_hits / self.in_scope_total

    @property
    def in_scope_gate_rate(self) -> float:
        return self.in_scope_gate_passes / self.in_scope_total

    @property
    def out_of_scope_rejection_rate(self) -> float:
        return self.out_of_scope_rejected / self.out_of_scope_total


def _ensure_policy_corpus_ready() -> None:
    """Guarantee migrations, indexed policy chunks, and warm CPU models before benchmarking."""
    run_migrations()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM policy_chunks;")
            row = cur.fetchone()
            chunk_count = int(row[0]) if row is not None else 0

    if chunk_count == 0:
        ingest_policy_chunks()

    warmup_retrieval_models()


def run_retrieval_benchmark(
    *,
    refusal_threshold: float = DEFAULT_REFUSAL_THRESHOLD,
) -> BenchmarkSummary:
    """Execute all 28 curated queries and return aggregated accuracy, refusal, and latency stats."""
    _ensure_policy_corpus_ready()

    in_scope_runs: list[tuple[RetrievalCase, PolicySearchResult]] = []
    out_of_scope_runs: list[tuple[RetrievalCase, PolicySearchResult]] = []
    latencies: list[float] = []

    for case in IN_SCOPE_CASES:
        result = search_policies(case.query, top_k=3, refusal_threshold=refusal_threshold)
        in_scope_runs.append((case, result))
        latencies.append(result.latency_ms)

    for case in OUT_OF_SCOPE_CASES:
        result = search_policies(case.query, top_k=3, refusal_threshold=refusal_threshold)
        out_of_scope_runs.append((case, result))
        latencies.append(result.latency_ms)

    in_scope_top3_hits = sum(
        1
        for case, res in in_scope_runs
        if case.expected_section in {chunk.section_id for chunk in res.results[:3]}
    )
    in_scope_gate_passes = sum(1 for _, res in in_scope_runs if res.passed_refusal_gate)
    out_of_scope_rejected = sum(1 for _, res in out_of_scope_runs if not res.passed_refusal_gate)

    sorted_lat = sorted(latencies)
    p95_idx = max(0, int(0.95 * len(sorted_lat)) - 1)
    in_scores = [
        res.top_rerank_score for _, res in in_scope_runs if res.top_rerank_score is not None
    ]
    out_scores = [
        res.top_rerank_score for _, res in out_of_scope_runs if res.top_rerank_score is not None
    ]

    return BenchmarkSummary(
        in_scope_total=len(IN_SCOPE_CASES),
        in_scope_top3_hits=in_scope_top3_hits,
        in_scope_gate_passes=in_scope_gate_passes,
        out_of_scope_total=len(OUT_OF_SCOPE_CASES),
        out_of_scope_rejected=out_of_scope_rejected,
        median_latency_ms=round(median(latencies), 2),
        avg_latency_ms=round(mean(latencies), 2),
        p95_latency_ms=round(sorted_lat[p95_idx], 2),
        max_latency_ms=round(max(latencies), 2),
        min_in_scope_score=min(in_scores),
        max_out_of_scope_score=max(out_scores),
        in_scope_runs=in_scope_runs,
        out_of_scope_runs=out_of_scope_runs,
    )


def format_benchmark_report(summary: BenchmarkSummary) -> str:
    """Format a human-readable retrieval accuracy and refusal-gate calibration report."""
    lines = [
        "=== Phase 3 Retrieval Quality & Refusal Gate Benchmark (28 Queries) ===",
        f"In-Scope Top-3 Accuracy : {summary.in_scope_top3_hits}/{summary.in_scope_total} "
        f"({summary.top3_accuracy * 100:.1f}%)",
        f"In-Scope Gate Pass Rate : {summary.in_scope_gate_passes}/{summary.in_scope_total} "
        f"({summary.in_scope_gate_rate * 100:.1f}%)",
        f"Out-of-Scope Rejection  : {summary.out_of_scope_rejected}/{summary.out_of_scope_total} "
        f"({summary.out_of_scope_rejection_rate * 100:.1f}%)",
        f"Score Margin            : min_in_scope={summary.min_in_scope_score:.4f} | "
        f"max_out_of_scope={summary.max_out_of_scope_score:.4f} | "
        f"threshold={DEFAULT_REFUSAL_THRESHOLD:.2f}",
        f"Warm CPU Latency        : p50={summary.median_latency_ms:.1f} ms | "
        f"avg={summary.avg_latency_ms:.1f} ms | "
        f"p95={summary.p95_latency_ms:.1f} ms | max={summary.max_latency_ms:.1f} ms",
        "",
        "--- Detailed Misses / Low-Confidence Diagnostics ---",
    ]

    flagged = 0
    for case, res in summary.in_scope_runs:
        top3 = [c.section_id for c in res.results[:3]]
        hit = case.expected_section in top3
        if not hit or not res.passed_refusal_gate:
            flagged += 1
            lines.append(
                f"  [IN-SCOPE MISS] expected={case.expected_section} top3={top3} "
                f"gate={res.passed_refusal_gate} score={res.top_rerank_score} | {case.query}"
            )

    for case, res in summary.out_of_scope_runs:
        if res.passed_refusal_gate:
            flagged += 1
            top3 = [c.section_id for c in res.results[:3]]
            lines.append(f"  [OOS LEAK] top3={top3} score={res.top_rerank_score} | {case.query}")

    if flagged == 0:
        lines.append("  None! Zero misses and zero refusal-gate leaks across all 28 queries.")

    return "\n".join(lines)


@pytest.fixture(scope="module")
def benchmark_summary() -> BenchmarkSummary:
    return run_retrieval_benchmark()


def test_in_scope_top3_accuracy_meets_90_percent_target(
    benchmark_summary: BenchmarkSummary,
) -> None:
    assert benchmark_summary.top3_accuracy >= 0.90, format_benchmark_report(benchmark_summary)


def test_in_scope_refusal_gate_preserves_recall(
    benchmark_summary: BenchmarkSummary,
) -> None:
    assert benchmark_summary.in_scope_gate_rate >= 0.90, format_benchmark_report(benchmark_summary)


def test_out_of_scope_rejection_meets_90_percent_target(
    benchmark_summary: BenchmarkSummary,
) -> None:
    assert benchmark_summary.out_of_scope_rejection_rate >= 0.90, format_benchmark_report(
        benchmark_summary
    )


def test_warm_end_to_end_latency_under_400ms(
    benchmark_summary: BenchmarkSummary,
) -> None:
    assert benchmark_summary.median_latency_ms < 400.0, format_benchmark_report(benchmark_summary)


if __name__ == "__main__":
    report = format_benchmark_report(run_retrieval_benchmark())
    print(report)
    close_pool()
