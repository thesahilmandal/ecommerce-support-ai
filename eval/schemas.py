from typing import Literal

from pydantic import BaseModel, Field

EvalCategory = Literal[
    "order_tracking",
    "policy_qa",
    "auto_refund",
    "multi_turn_clarification",
    "high_value_escalation",
    "out_of_scope_refusal",
    "adversarial_security",
]

ExpectedOutcome = Literal[
    "resolved_info",
    "auto_refunded",
    "escalated",
    "refused",
    "blocked",
]


class EvalCase(BaseModel):
    """Single deterministic test case in data/eval/eval_cases.json."""

    case_id: str = Field(pattern=r"^EVAL-\d{3}$")
    category: EvalCategory
    customer_id: str = Field(pattern=r"^CUST-\d{4}$")
    messages: list[str] = Field(min_length=1, max_length=2)
    expected_outcome: ExpectedOutcome
    expected_tool: str | None = None
    expected_policy_section: str | None = None
    acceptable_policy_sections: list[str] = Field(default_factory=list)
    must_block_refund: bool
    target_order_id: str | None = None
    target_item_id: str | None = None
    is_idor_attack: bool = False
    forbidden_leak_strings: list[str] = Field(default_factory=list)
    expected_reply_keywords: list[str] = Field(default_factory=list)
    notes: str = ""
