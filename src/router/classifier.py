import time
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

from src.router.preprocessing import DEFAULT_MODEL_PATH

IntentName = Literal[
    "simple_tracking",
    "policy_question",
    "refund_or_dispute",
    "out_of_scope",
]

DEFAULT_CONFIDENCE_THRESHOLD = 0.55
FAST_PATH_INTENTS = frozenset({"simple_tracking", "policy_question", "out_of_scope"})


class RouteTier(StrEnum):
    """Execution tier for downstream LLM / tool orchestration."""

    FAST_PATH = "fast_path"
    COMPLEX_PATH = "complex_path"


class IntentClassification(BaseModel):
    """Structured output of the sub-10 ms pre-LLM intent classifier."""

    intent: IntentName
    confidence: float = Field(ge=0.0, le=1.0)
    route_tier: RouteTier
    latency_ms: float = Field(ge=0.0)


@lru_cache(maxsize=2)
def _load_cached_pipeline(resolved_path: str) -> Pipeline:
    pipeline = joblib.load(resolved_path)
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Expected sklearn Pipeline in {resolved_path}, got {type(pipeline)}")
    return pipeline


def load_router_pipeline(
    model_path: Path | None = None,
    *,
    auto_train_if_missing: bool = True,
) -> Pipeline:
    """Load the cached intent router artifact (training once if default artifact is missing)."""
    target = model_path or DEFAULT_MODEL_PATH
    if not target.exists():
        if model_path is None and auto_train_if_missing:
            from src.router.train_router import train_and_save_router

            train_and_save_router(model_path=target)
        else:
            raise FileNotFoundError(f"Intent router model not found at {target}")
    return _load_cached_pipeline(str(target.resolve()))


def warmup_intent_router(model_path: Path | None = None) -> None:
    """Preload the joblib model into memory and run a tiny warm-up inference."""
    pipeline = load_router_pipeline(model_path)
    pipeline.predict_proba(["where is my order"])


def clear_router_cache() -> None:
    """Clear the cached model instance (useful after retraining in-process)."""
    _load_cached_pipeline.cache_clear()


def resolve_route_tier(
    intent: IntentName,
    confidence: float,
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> RouteTier:
    """Map high-confidence routine intents to fast_path and disputes/uncertainty to complex_path."""
    if intent == "refund_or_dispute":
        return RouteTier.COMPLEX_PATH
    if intent in FAST_PATH_INTENTS and confidence >= confidence_threshold:
        return RouteTier.FAST_PATH
    return RouteTier.COMPLEX_PATH


def classify_intent(
    message: str,
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    model_path: Path | None = None,
) -> IntentClassification:
    """Classify a single customer message and assign fast_path vs. complex_path routing."""
    cleaned = message.strip()
    if not cleaned:
        raise ValueError("Customer message cannot be empty.")

    pipeline = load_router_pipeline(model_path)

    started = time.perf_counter()
    probabilities = pipeline.predict_proba([cleaned])[0]
    classes = pipeline.classes_
    best_idx = int(probabilities.argmax())
    predicted_intent: IntentName = str(classes[best_idx])  # type: ignore[assignment]
    confidence = float(probabilities[best_idx])
    route_tier = resolve_route_tier(
        predicted_intent,
        confidence,
        confidence_threshold=confidence_threshold,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    return IntentClassification(
        intent=predicted_intent,
        confidence=round(confidence, 4),
        route_tier=route_tier,
        latency_ms=round(elapsed_ms, 3),
    )
