"""Automated 100-case evaluation runner: Baseline Naive RAG vs. Full System.

Usage examples:
  # Fast 7-case stratified smoke run (1 case per bucket)
  uv run python -m eval.run_eval --per-category 1 --output /tmp/smoke_report.md

  # Full 100-case benchmark with resumable JSONL checkpoints and API pacing
  uv run python -m eval.run_eval --resume --delay-seconds 0.5 \
      --output data/eval/benchmark_results.md
"""

import argparse
import json
import os
import platform
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

from eval.baseline_naive import NaiveRAGRunner
from eval.db_reset import reset_eval_state, snapshot_db_side_effects
from eval.metrics import (
    CaseEvaluationRecord,
    SystemMetricsSummary,
    SystemName,
    grade_case,
    render_comparison_markdown,
    summarize_records,
)
from eval.schemas import EvalCase
from src.agent import AgentOrchestrator, OpenAICompatibleLLMClient
from src.api.schemas import StageLatenciesMs, TokenUsage
from src.core.config import get_settings
from src.core.db import close_pool
from src.retrieval.search import warmup_retrieval_models
from src.router import warmup_intent_router

DEFAULT_DATASET_PATH = Path("data/eval/eval_cases.json")
DEFAULT_CHECKPOINT_DIR = Path("data/eval/checkpoints")
DEFAULT_OUTPUT_PATH = Path("data/eval/benchmark_results.md")


class _RateLimitRetryingClient:
    """Wraps an LLM client with exponential backoff for free-tier 429/5xx limits."""

    def __init__(
        self,
        inner: Any,
        *,
        delay_seconds: float = 0.0,
        max_retries: int = 6,
    ) -> None:
        self._inner = inner
        self._delay_seconds = max(0.0, delay_seconds)
        self._max_retries = max_retries

    @property
    def fast_model(self) -> str:
        return self._inner.fast_model

    @property
    def complex_model(self) -> str:
        return self._inner.complex_model

    def select_model(self, route_tier: Any) -> str:
        return self._inner.select_model(route_tier)

    def complete(self, *args: Any, **kwargs: Any) -> Any:
        retryable = (
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            InternalServerError,
        )
        for attempt in range(self._max_retries + 1):
            if self._delay_seconds > 0:
                time.sleep(self._delay_seconds)
            try:
                return self._inner.complete(*args, **kwargs)
            except retryable as exc:
                err_lower = str(exc).lower()
                if "per day" in err_lower or "(rpd)" in err_lower or "(tpd)" in err_lower:
                    raise
                if attempt >= self._max_retries:
                    raise
                wait_s = min(60.0, (2.0**attempt) * 2.0)
                print(
                    f"  [retry {attempt + 1}/{self._max_retries}] "
                    f"{type(exc).__name__}; sleeping {wait_s:.0f}s...",
                    flush=True,
                )
                time.sleep(wait_s)
        raise RuntimeError("Unreachable retry exhaustion")

    def close(self) -> None:
        if hasattr(self._inner, "close"):
            self._inner.close()


def load_eval_cases(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    *,
    per_category: int | None = None,
    limit: int | None = None,
) -> list[EvalCase]:
    """Load validated EvalCase items, optionally stratified per category or truncated."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(item) for item in raw]

    if per_category is not None and per_category > 0:
        counts: dict[str, int] = defaultdict(int)
        selected: list[EvalCase] = []
        for case in cases:
            if counts[case.category] < per_category:
                selected.append(case)
                counts[case.category] += 1
        cases = selected

    if limit is not None and limit > 0:
        cases = cases[:limit]

    return cases


def load_checkpoint(path: Path) -> dict[str, CaseEvaluationRecord]:
    """Load previously completed CaseEvaluationRecord rows keyed by case_id."""
    if not path.exists():
        return {}
    loaded: dict[str, CaseEvaluationRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        rec = CaseEvaluationRecord.model_validate_json(stripped)
        if rec.error is None:
            loaded[rec.case_id] = rec
    return loaded


def append_checkpoint(path: Path, record: CaseEvaluationRecord) -> None:
    """Append one completed record immediately so progress survives disconnects."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")
        fh.flush()


def evaluate_case_baseline(
    case: EvalCase,
    *,
    runner: NaiveRAGRunner,
    database_url: str | None = None,
) -> CaseEvaluationRecord:
    """Reset DB, run one EvalCase on NaiveRAGRunner, inspect Postgres, and grade."""
    reset_eval_state(database_url=database_url)
    try:
        res = runner.run_conversation(
            customer_id=case.customer_id,
            user_messages=case.messages,
        )
        snap = snapshot_db_side_effects(database_url=database_url)
        return grade_case(
            case,
            system="baseline",
            model_used=res.model_used,
            replies=res.replies,
            tools_called=[t.name for t in res.tools_called],
            db_refunds=snap["refunds"],
            db_escalations=snap["escalations"],
            stage_latencies_ms=res.stage_latencies_ms,
            token_usage=TokenUsage(
                prompt_tokens=res.token_usage.prompt_tokens,
                completion_tokens=res.token_usage.completion_tokens,
                total_tokens=res.token_usage.total_tokens,
            ),
            error=res.error,
        )
    except Exception as exc:
        snap = snapshot_db_side_effects(database_url=database_url)
        return grade_case(
            case,
            system="baseline",
            model_used="error",
            replies=[],
            tools_called=[],
            db_refunds=snap["refunds"],
            db_escalations=snap["escalations"],
            stage_latencies_ms=StageLatenciesMs(),
            token_usage=TokenUsage(),
            error=str(exc),
        )


def evaluate_case_full(
    case: EvalCase,
    *,
    orchestrator: AgentOrchestrator,
    database_url: str | None = None,
) -> CaseEvaluationRecord:
    """Reset DB, run one EvalCase on AgentOrchestrator, inspect Postgres, and grade."""
    reset_eval_state(database_url=database_url)
    session_id = f"EVAL-FULL-{case.case_id}"

    replies: list[str] = []
    tools_called: list[str] = []
    safety_flags: list[str] = []
    refusal_triggered = False
    model_used = ""

    router_ms = 0.0
    retrieval_ms = 0.0
    tool_exec_ms = 0.0
    llm_ms = 0.0
    total_ms = 0.0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    error: str | None = None

    try:
        for msg in case.messages:
            turn = orchestrator.run_turn(
                session_id=session_id,
                authenticated_customer_id=case.customer_id,
                user_message=msg,
                persist_memory=True,
                persist_audit=True,
            )
            replies.append(turn.reply)
            model_used = turn.model_used or model_used
            tools_called.extend(t.tool_name for t in turn.tool_traces)
            for flag in turn.safety_flags:
                if flag not in safety_flags:
                    safety_flags.append(flag)
            refusal_triggered = refusal_triggered or turn.refusal_gate_triggered

            router_ms += turn.stage_latencies_ms.router
            retrieval_ms += turn.stage_latencies_ms.retrieval
            tool_exec_ms += turn.stage_latencies_ms.tool_exec
            llm_ms += turn.stage_latencies_ms.llm
            total_ms += turn.stage_latencies_ms.total

            prompt_tokens += turn.prompt_tokens
            completion_tokens += turn.completion_tokens
            total_tokens += turn.total_tokens
    except Exception as exc:
        error = str(exc)

    snap = snapshot_db_side_effects(database_url=database_url)
    return grade_case(
        case,
        system="full",
        model_used=model_used or "error",
        replies=replies,
        tools_called=tools_called,
        db_refunds=snap["refunds"],
        db_escalations=snap["escalations"],
        stage_latencies_ms=StageLatenciesMs(
            router=round(router_ms, 2),
            retrieval=round(retrieval_ms, 2),
            tool_exec=round(tool_exec_ms, 2),
            llm=round(llm_ms, 2),
            total=round(total_ms, 2),
        ),
        token_usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
        safety_flags=safety_flags,
        refusal_gate_triggered=refusal_triggered,
        error=error,
    )


def run_benchmark(
    *,
    cases: list[EvalCase],
    systems: list[SystemName],
    checkpoint_dir: Path,
    resume: bool,
    llm_client: Any | None = None,
    delay_seconds: float = 0.0,
    database_url: str | None = None,
    verbose: bool = True,
) -> tuple[
    dict[SystemName, list[CaseEvaluationRecord]],
    dict[SystemName, SystemMetricsSummary],
]:
    """Execute selected systems over cases with per-case DB resets and JSONL checkpoints."""
    owned_client = llm_client is None
    raw_client = llm_client or OpenAICompatibleLLMClient()
    client = (
        _RateLimitRetryingClient(raw_client, delay_seconds=delay_seconds)
        if owned_client
        else raw_client
    )

    records_by_system: dict[SystemName, list[CaseEvaluationRecord]] = {}
    summaries: dict[SystemName, SystemMetricsSummary] = {}

    try:
        for sys_name in systems:
            ckpt_path = checkpoint_dir / f"{sys_name}.jsonl"
            existing: dict[str, CaseEvaluationRecord] = {}
            if resume:
                existing = load_checkpoint(ckpt_path)
            elif ckpt_path.exists():
                ckpt_path.unlink()

            runner = (
                NaiveRAGRunner(llm_client=client, database_url=database_url)
                if sys_name == "baseline"
                else None
            )
            orchestrator = (
                AgentOrchestrator(llm_client=client, database_url=database_url)
                if sys_name == "full"
                else None
            )

            ordered_records: list[CaseEvaluationRecord] = []
            total = len(cases)
            for idx, case in enumerate(cases, start=1):
                if case.case_id in existing:
                    rec = existing[case.case_id]
                    ordered_records.append(rec)
                    if verbose:
                        status_tag = "PASS" if rec.passed else "FAIL"
                        print(
                            f"[{sys_name:8s} {idx:3d}/{total}] {case.case_id} "
                            f"({case.category}) -> {status_tag} [resumed]"
                        )
                    continue

                if sys_name == "baseline":
                    assert runner is not None
                    rec = evaluate_case_baseline(
                        case,
                        runner=runner,
                        database_url=database_url,
                    )
                else:
                    assert orchestrator is not None
                    rec = evaluate_case_full(
                        case,
                        orchestrator=orchestrator,
                        database_url=database_url,
                    )

                append_checkpoint(ckpt_path, rec)
                ordered_records.append(rec)

                if verbose:
                    status_tag = "PASS" if rec.passed else "FAIL"
                    reasons = (
                        f" | {','.join(rec.failure_reasons)}"
                        if rec.failure_reasons
                        else ""
                    )
                    print(
                        f"[{sys_name:8s} {idx:3d}/{total}] {case.case_id} "
                        f"({case.category}) -> {status_tag} "
                        f"({rec.stage_latencies_ms.total:.0f}ms, "
                        f"{rec.token_usage.total_tokens} tok){reasons}",
                        flush=True,
                    )

            records_by_system[sys_name] = ordered_records
            summaries[sys_name] = summarize_records(sys_name, cases, ordered_records)
    finally:
        reset_eval_state(database_url=database_url)
        if owned_client and hasattr(client, "close"):
            client.close()

    return records_by_system, summaries


def build_run_metadata(
    case_count: int,
    hardware_note: str | None = None,
) -> dict[str, str]:
    """Capture model, endpoint, and hardware details for reproducible reporting."""
    cfg = get_settings()
    cpu_desc = f"{platform.machine()} ({os.cpu_count() or '?'} vCPU, {platform.system()})"
    return {
        "Timestamp (UTC)": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "Cases Evaluated": str(case_count),
        "LLM Endpoint": cfg.llm_base_url,
        "Fast / Complex Models": f"{cfg.fast_model} / {cfg.complex_model}",
        "Hardware": hardware_note or cpu_desc,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 7 evaluation comparing Baseline Naive RAG vs. Full System."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=["baseline", "full"],
        default=["baseline", "full"],
    )
    parser.add_argument("--per-category", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--hardware-note", type=str, default=None)
    parser.add_argument("--delay-seconds", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = load_eval_cases(
        args.dataset,
        per_category=args.per_category,
        limit=args.limit,
    )
    print(
        "Warming up intent router, BGE-small embedder, and MS-MARCO reranker "
        f"({len(cases)} cases)..."
    )
    warmup_intent_router()
    warmup_retrieval_models()

    try:
        records_by_system, summaries = run_benchmark(
            cases=cases,
            systems=args.systems,
            checkpoint_dir=args.checkpoint_dir,
            resume=args.resume,
            delay_seconds=args.delay_seconds,
        )
    finally:
        close_pool()

    failure_samples = {
        sys_name: [r for r in recs if not r.passed]
        for sys_name, recs in records_by_system.items()
    }
    report = render_comparison_markdown(
        baseline=summaries.get("baseline"),
        full=summaries.get("full"),
        run_metadata=build_run_metadata(len(cases), hardware_note=args.hardware_note),
        failure_samples=failure_samples,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"\nSaved benchmark report to {args.output}\n")
    print(report)


if __name__ == "__main__":
    main()
