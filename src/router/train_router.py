import csv
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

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


@dataclass(frozen=True)
class RouterTrainingResult:
    """Evaluation summary and artifact metadata from a stratified 80/20 router run."""

    train_size: int
    test_size: int
    accuracy: float
    macro_f1: float
    cv_macro_f1: float
    refund_as_out_of_scope: int
    model_path: Path
    model_size_bytes: int
    labels: tuple[str, ...]
    report_text: str
    confusion: list[list[int]]
    misclassified: list[tuple[str, str, str]]


def load_intent_dataset(dataset_path: Path | None = None) -> tuple[list[str], list[str]]:
    """Load and validate labeled (text, intent) rows from CSV."""
    target = dataset_path or DEFAULT_DATASET_PATH
    if not target.exists():
        raise FileNotFoundError(f"Intent dataset not found at {target}")

    texts: list[str] = []
    labels: list[str] = []
    valid_labels = set(INTENT_LABELS)

    with target.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or {"text", "intent"} - set(reader.fieldnames):
            raise ValueError("Intent CSV must contain 'text' and 'intent' columns.")

        for row_num, row in enumerate(reader, start=2):
            text = (row.get("text") or "").strip()
            intent = (row.get("intent") or "").strip()
            if not text:
                raise ValueError(f"Empty text at CSV line {row_num}.")
            if intent not in valid_labels:
                raise ValueError(f"Unknown intent '{intent}' at CSV line {row_num}.")
            texts.append(text)
            labels.append(intent)

    if len(texts) < 40:
        raise ValueError(f"Intent dataset is too small ({len(texts)} rows).")
    return texts, labels


def build_router_pipeline() -> Pipeline:
    """Construct the TF-IDF (1-2 grams) + Logistic Regression intent classifier."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_router_text,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b\w+\b",
                    min_df=1,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=3.0,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def format_confusion_matrix(labels: tuple[str, ...], matrix: list[list[int]]) -> str:
    """Render a readable labeled confusion matrix (rows=actual, cols=predicted)."""
    col_width = max(len(lbl) for lbl in labels) + 2
    header = " " * col_width + "".join(f"{lbl:>{col_width}}" for lbl in labels)
    rows = [header]
    for label, counts in zip(labels, matrix, strict=True):
        row_cells = "".join(f"{count:>{col_width}d}" for count in counts)
        rows.append(f"{label:<{col_width}}{row_cells}")
    return "\n".join(rows)


def train_and_save_router(
    dataset_path: Path | None = None,
    model_path: Path | None = None,
    *,
    test_size: float = 0.20,
    random_state: int = 42,
) -> RouterTrainingResult:
    """Run stratified 80/20 training/evaluation and persist models/intent_router.joblib."""
    texts, labels = load_intent_dataset(dataset_path)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(
        build_router_pipeline(),
        texts,
        labels,
        cv=cv,
        scoring="f1_macro",
    )
    cv_macro_f1 = float(cv_scores.mean())

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        stratify=labels,
        random_state=random_state,
    )

    pipeline = build_router_pipeline()
    pipeline.fit(x_train, y_train)
    y_pred = list(pipeline.predict(x_test))

    macro_f1 = float(f1_score(y_test, y_pred, labels=list(INTENT_LABELS), average="macro"))
    acc = float(accuracy_score(y_test, y_pred))
    report_text = str(
        classification_report(
            y_test,
            y_pred,
            labels=list(INTENT_LABELS),
            digits=4,
            zero_division=0,
        )
    )
    cm = confusion_matrix(y_test, y_pred, labels=list(INTENT_LABELS)).tolist()

    refund_idx = INTENT_LABELS.index("refund_or_dispute")
    oos_idx = INTENT_LABELS.index("out_of_scope")
    refund_as_oos = int(cm[refund_idx][oos_idx])

    misclassified = [
        (text, actual, pred)
        for text, actual, pred in zip(x_test, y_test, y_pred, strict=True)
        if actual != pred
    ]

    output_path = model_path or DEFAULT_MODEL_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path, compress=3)
    size_bytes = output_path.stat().st_size

    return RouterTrainingResult(
        train_size=len(x_train),
        test_size=len(x_test),
        accuracy=round(acc, 4),
        macro_f1=round(macro_f1, 4),
        cv_macro_f1=round(cv_macro_f1, 4),
        refund_as_out_of_scope=refund_as_oos,
        model_path=output_path,
        model_size_bytes=size_bytes,
        labels=INTENT_LABELS,
        report_text=report_text,
        confusion=cm,
        misclassified=misclassified,
    )


def format_training_summary(result: RouterTrainingResult) -> str:
    """Format full held-out evaluation metrics, confusion matrix, and error breakdown."""
    size_kb = result.model_size_bytes / 1024.0
    lines = [
        "=== Phase 4 Intent Router Training Report (Stratified 80/20 Split) ===",
        f"Train / Test Split       : {result.train_size} / {result.test_size}",
        f"Held-Out Accuracy        : {result.accuracy:.4f}",
        f"Held-Out Macro F1        : {result.macro_f1:.4f} (target >= 0.8800)",
        f"5-Fold CV Macro F1       : {result.cv_macro_f1:.4f}",
        f"refund_or_dispute -> OOS : {result.refund_as_out_of_scope} (target == 0)",
        f"Saved Model Artifact     : {result.model_path} ({size_kb:.1f} KB, target < 1024 KB)",
        "",
        "--- Classification Report ---",
        result.report_text.rstrip(),
        "",
        "--- Confusion Matrix (Rows = Actual, Cols = Predicted) ---",
        format_confusion_matrix(result.labels, result.confusion),
        "",
        f"--- Held-Out Misclassifications ({len(result.misclassified)}) ---",
    ]
    if not result.misclassified:
        lines.append("  None!")
    else:
        for text, actual, pred in result.misclassified:
            lines.append(f"  actual={actual:17s} | pred={pred:17s} | {text}")
    return "\n".join(lines)


if __name__ == "__main__":
    summary = train_and_save_router()
    print(format_training_summary(summary))
