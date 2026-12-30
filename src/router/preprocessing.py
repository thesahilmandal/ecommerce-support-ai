import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "router" / "intent_dataset.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "intent_router.joblib"

INTENT_LABELS: tuple[str, ...] = (
    "simple_tracking",
    "policy_question",
    "refund_or_dispute",
    "out_of_scope",
)

_ORDER_ID_RE = re.compile(r"#?\bord[\s_-]*\d+\b", flags=re.IGNORECASE)
_ITEM_ID_RE = re.compile(r"\bitem[\s_-]*\d+[\s_-]*\d+\b", flags=re.IGNORECASE)


def normalize_router_text(text: str) -> str:
    """Lowercase text and normalize order/item IDs so unseen IDs generalize cleanly."""
    lowered = text.lower()
    lowered = _ITEM_ID_RE.sub(" item_id_ref ", lowered)
    lowered = _ORDER_ID_RE.sub(" order_id_ref ", lowered)
    return lowered
