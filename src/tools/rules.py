from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from types import MappingProxyType

# Immutable financial thresholds (exact Decimal arithmetic; never use float for money)
AUTO_REFUND_CAP_INR = Decimal("2000.00")
HIGH_VALUE_URGENT_THRESHOLD_INR = Decimal("10000.00")
OPENED_CONSUMABLE_RETURN_WINDOW_DAYS = 0

# Return window (in days from delivery_date) per product category.
# Matches policy clauses authored in Phase 3.
CATEGORY_RETURN_WINDOW_DAYS: MappingProxyType[str, int] = MappingProxyType(
    {
        "electronics": 7,
        "apparel": 14,
        "footwear": 14,
        "cosmetics": 7,  # Sealed only; opened cosmetics drop to 0 days
        "home_kitchen": 14,
        "accessories": 14,
    }
)


class EligibilityVerdict(StrEnum):
    """Deterministic outcomes returned by the Financial Firewall."""

    AUTO_REFUND_ELIGIBLE = "AUTO_REFUND_ELIGIBLE"
    ESCALATE_HIGH_VALUE = "ESCALATE_HIGH_VALUE"
    INELIGIBLE_WINDOW_EXPIRED = "INELIGIBLE_WINDOW_EXPIRED"
    INELIGIBLE_CATEGORY = "INELIGIBLE_CATEGORY"
    INELIGIBLE_ORDER_STATUS = "INELIGIBLE_ORDER_STATUS"
    ALREADY_REFUNDED = "ALREADY_REFUNDED"
    OWNERSHIP_DENIED = "OWNERSHIP_DENIED"


class EscalationPriority(StrEnum):
    """Allowed priorities matching escalation_tickets CHECK constraint."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


@dataclass(frozen=True)
class RuleEvaluationResult:
    """Pure output of deterministic rule checks for an order item."""

    verdict: EligibilityVerdict
    reason_detail: str
    max_return_window_days: int
    auto_refund_cap_inr: Decimal = AUTO_REFUND_CAP_INR


def get_return_window_days(category: str, is_opened_consumable: bool) -> int:
    """Return allowed return window in days for a product category and hygiene state."""
    if category == "cosmetics" and is_opened_consumable:
        return OPENED_CONSUMABLE_RETURN_WINDOW_DAYS

    return CATEGORY_RETURN_WINDOW_DAYS.get(category, 0)


def evaluate_item_eligibility(
    *,
    order_status: str,
    category: str,
    is_opened_consumable: bool,
    days_since_delivery: int | None,
    item_total_inr: Decimal,
    has_active_refund: bool,
) -> RuleEvaluationResult:
    """Apply the Financial Firewall rules in strict security-first order.

    Evaluation order (ownership must already be verified before calling):
      1. Order must be delivered with a valid delivery_date.
      2. Item must not already have an active (non-rejected) refund.
      3. Category/hygiene rules (e.g., opened cosmetics are non-returnable).
      4. Return window check (evaluated BEFORE cap so expired high-value orders are blocked).
      5. Auto-refund rupee cap (<= ₹2,000.00 auto-approved; > ₹2,000.00 escalated).
    """
    max_window = get_return_window_days(category, is_opened_consumable)

    if order_status != "delivered" or days_since_delivery is None:
        return RuleEvaluationResult(
            verdict=EligibilityVerdict.INELIGIBLE_ORDER_STATUS,
            reason_detail=(
                f"Order status is '{order_status}'; refunds are only evaluated "
                "for delivered items."
            ),
            max_return_window_days=max_window,
        )

    if has_active_refund:
        return RuleEvaluationResult(
            verdict=EligibilityVerdict.ALREADY_REFUNDED,
            reason_detail="An active refund request already exists for this order item.",
            max_return_window_days=max_window,
        )

    if category == "cosmetics" and is_opened_consumable:
        return RuleEvaluationResult(
            verdict=EligibilityVerdict.INELIGIBLE_CATEGORY,
            reason_detail="Opened cosmetic or hygiene items are non-returnable under policy.",
            max_return_window_days=OPENED_CONSUMABLE_RETURN_WINDOW_DAYS,
        )

    if max_window <= 0:
        return RuleEvaluationResult(
            verdict=EligibilityVerdict.INELIGIBLE_CATEGORY,
            reason_detail=f"Category '{category}' is not eligible for self-service returns.",
            max_return_window_days=max_window,
        )

    if days_since_delivery > max_window:
        return RuleEvaluationResult(
            verdict=EligibilityVerdict.INELIGIBLE_WINDOW_EXPIRED,
            reason_detail=(
                f"Delivered {days_since_delivery} days ago, outside the "
                f"{max_window}-day return window for '{category}'."
            ),
            max_return_window_days=max_window,
        )

    if item_total_inr > AUTO_REFUND_CAP_INR:
        return RuleEvaluationResult(
            verdict=EligibilityVerdict.ESCALATE_HIGH_VALUE,
            reason_detail=(
                f"Item amount INR {item_total_inr:.2f} exceeds the INR "
                f"{AUTO_REFUND_CAP_INR:.2f} auto-refund cap; human escalation required."
            ),
            max_return_window_days=max_window,
        )

    return RuleEvaluationResult(
        verdict=EligibilityVerdict.AUTO_REFUND_ELIGIBLE,
        reason_detail=(
            f"Delivered {days_since_delivery} days ago (within {max_window}-day window) "
            f"and INR {item_total_inr:.2f} is within the INR {AUTO_REFUND_CAP_INR:.2f} cap."
        ),
        max_return_window_days=max_window,
    )


def determine_escalation_priority(
    *,
    reason_code: str,
    item_amount_inr: Decimal | None = None,
    customer_tier: str = "standard",
) -> EscalationPriority:
    """Assign deterministic support priority for human specialist escalation."""
    normalized_reason = reason_code.strip().lower()

    if "fraud" in normalized_reason or "security" in normalized_reason:
        return EscalationPriority.URGENT

    if item_amount_inr is not None and item_amount_inr >= HIGH_VALUE_URGENT_THRESHOLD_INR:
        return EscalationPriority.URGENT

    if customer_tier == "vip" or (
        item_amount_inr is not None and item_amount_inr > AUTO_REFUND_CAP_INR
    ):
        return EscalationPriority.HIGH

    return EscalationPriority.NORMAL
