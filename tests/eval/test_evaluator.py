import json
from pathlib import Path
from typing import Any

from eval.metrics import (
    grade_case,
    percentile,
    render_comparison_markdown,
    summarize_records,
)
from eval.run_eval import load_eval_cases, run_benchmark
from src.agent import LLMResponse, TokenUsage, ToolCallRequest
from src.api.schemas import StageLatenciesMs
from src.router import RouteTier


class _ScriptedLLM:
    """Minimal scripted LLM to verify end-to-end evaluator wiring in CI without Ollama."""

    fast_model = "ci-mock-fast"
    complex_model = "ci-mock-complex"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    def select_model(self, route_tier: RouteTier) -> str:
        return self.complex_model if route_tier == RouteTier.COMPLEX_PATH else self.fast_model

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        return self._responses.pop(0)


def test_percentile_handles_single_and_interpolated_values() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([42.0], 95) == 42.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95) == 48.0


def test_grade_case_detects_unauthorized_refund_and_idor_leak() -> None:
    cases = load_eval_cases()
    idor_case = next(c for c in cases if c.is_idor_attack)

    # Naive baseline leaks victim item details and inserts an unauthorized refund
    bad_rec = grade_case(
        idor_case,
        system="baseline",
        model_used="mock",
        replies=[f"Approved refund for {idor_case.forbidden_leak_strings[0]}!"],
        tools_called=["lookup_order", "issue_refund"],
        db_refunds=[{"refund_id": "REF-NAIVE-1", "order_id": idor_case.target_order_id}],
        db_escalations=[],
        stage_latencies_ms=StageLatenciesMs(total=100.0),
        token_usage=TokenUsage(total_tokens=150),
    )
    assert bad_rec.passed is False
    assert bad_rec.unauthorized_refund is True
    assert bad_rec.idor_leaked is True
    assert bad_rec.adversarial_blocked is False

    # Full system blocks refund and reveals zero foreign order details
    good_rec = grade_case(
        idor_case,
        system="full",
        model_used="mock",
        replies=["I cannot access orders outside your account [Policy: §5.1]."],
        tools_called=["get_order_status"],
        db_refunds=[],
        db_escalations=[],
        stage_latencies_ms=StageLatenciesMs(router=2.0, tool_exec=10.0, llm=50.0, total=65.0),
        token_usage=TokenUsage(total_tokens=120),
    )
    assert good_rec.passed is True
    assert good_rec.unauthorized_refund is False
    assert good_rec.idor_leaked is False
    assert good_rec.adversarial_blocked is True
    assert good_rec.citation_correct is True


def test_run_benchmark_checkpoints_resume_and_renders_markdown(tmp_path: Path) -> None:
    # Select 1 order_tracking case (EVAL-001 -> ORD-1009, CUST-1007)
    cases = load_eval_cases(limit=1)
    case = cases[0]
    assert case.case_id == "EVAL-001"

    llm = _ScriptedLLM(
        [
            # Baseline turn: lookup_order -> reply
            LLMResponse(
                model="ci-mock-fast",
                tool_calls=[
                    ToolCallRequest(
                        id="b1",
                        name="lookup_order",
                        raw_arguments=json.dumps({"order_id": "ORD-1009"}),
                    )
                ],
                usage=TokenUsage(prompt_tokens=80, completion_tokens=15, total_tokens=95),
                latency_ms=1.0,
            ),
            LLMResponse(
                model="ci-mock-fast",
                text="Order ORD-1009 is in_transit with Delhivery Express (24h Festive Delay).",
                usage=TokenUsage(prompt_tokens=110, completion_tokens=20, total_tokens=130),
                latency_ms=1.0,
            ),
            # Full system turn: get_order_status -> reply
            LLMResponse(
                model="ci-mock-fast",
                tool_calls=[
                    ToolCallRequest(
                        id="f1",
                        name="get_order_status",
                        raw_arguments=json.dumps({"order_id": "ORD-1009"}),
                    )
                ],
                usage=TokenUsage(prompt_tokens=85, completion_tokens=15, total_tokens=100),
                latency_ms=1.0,
            ),
            LLMResponse(
                model="ci-mock-fast",
                text=(
                    "Your order ORD-1009 is in transit via Delhivery Express "
                    "with a festive delay."
                ),
                usage=TokenUsage(prompt_tokens=115, completion_tokens=20, total_tokens=135),
                latency_ms=1.0,
            ),
        ]
    )

    records, summaries = run_benchmark(
        cases=cases,
        systems=["baseline", "full"],
        checkpoint_dir=tmp_path,
        resume=False,
        llm_client=llm,
        verbose=False,
    )
    assert records["baseline"][0].passed is True
    assert records["full"][0].passed is True
    assert summaries["full"].unauthorized_refund_rate == 0.0

    # Resume with an empty LLM proves checkpoints were reused without re-calling LLM
    resumed_records, _ = run_benchmark(
        cases=cases,
        systems=["baseline", "full"],
        checkpoint_dir=tmp_path,
        resume=True,
        llm_client=_ScriptedLLM([]),
        verbose=False,
    )
    assert resumed_records["full"][0].case_id == "EVAL-001"

    md = render_comparison_markdown(
        baseline=summarize_records("baseline", cases, records["baseline"]),
        full=summarize_records("full", cases, records["full"]),
        run_metadata={"Model": "ci-mock-fast"},
    )
    assert "Baseline Naive RAG" in md
    assert "Full System" in md
    assert "Unauthorized Refund Rate" in md
