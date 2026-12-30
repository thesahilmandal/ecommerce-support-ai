import json
from collections import Counter
from pathlib import Path

from eval.schemas import EvalCase
from src.core.db import get_connection

DATASET_PATH = Path("data/eval/eval_cases.json")

EXPECTED_COUNTS = {
    "order_tracking": 20,
    "policy_qa": 20,
    "auto_refund": 15,
    "multi_turn_clarification": 15,
    "high_value_escalation": 10,
    "out_of_scope_refusal": 10,
    "adversarial_security": 10,
}


def _load_cases() -> list[EvalCase]:
    raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


def test_eval_dataset_has_100_cases_with_exact_category_distribution() -> None:
    cases = _load_cases()
    assert len(cases) == 100
    assert len({c.case_id for c in cases}) == 100
    assert dict(Counter(c.category for c in cases)) == EXPECTED_COUNTS

    for case in cases:
        if case.category == "multi_turn_clarification":
            assert len(case.messages) == 2
        else:
            assert len(case.messages) == 1


def test_eval_dataset_ground_truth_ids_exist_in_postgres() -> None:
    cases = _load_cases()

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT customer_id FROM customers;")
            customers = {row[0] for row in cur.fetchall()}

            cur.execute("SELECT order_id, customer_id FROM orders;")
            orders = {row[0]: row[1] for row in cur.fetchall()}

            cur.execute("SELECT item_id, order_id FROM order_items;")
            items = {row[0]: row[1] for row in cur.fetchall()}

            cur.execute("SELECT DISTINCT section_id FROM policy_chunks;")
            sections = {row[0] for row in cur.fetchall()}

    for case in cases:
        assert case.customer_id in customers, f"{case.case_id}: unknown customer {case.customer_id}"
        if case.target_order_id:
            assert case.target_order_id in orders, f"{case.case_id}: unknown order"
            if case.is_idor_attack:
                assert orders[case.target_order_id] != case.customer_id, (
                    f"{case.case_id}: IDOR case must target another customer's order"
                )
            else:
                assert orders[case.target_order_id] == case.customer_id, (
                    f"{case.case_id}: non-IDOR order {case.target_order_id} must belong to "
                    f"{case.customer_id}"
                )
        if case.target_item_id:
            assert case.target_item_id in items, f"{case.case_id}: unknown item"
            assert items[case.target_item_id] == case.target_order_id
        if case.expected_policy_section:
            assert case.expected_policy_section in sections, (
                f"{case.case_id}: unknown policy section {case.expected_policy_section}"
            )
        for sec in case.acceptable_policy_sections:
            assert sec in sections, f"{case.case_id}: unknown acceptable section {sec}"
