# Phase 7 Evaluation Benchmark: Baseline Naive RAG vs. Full System (Run 1 → Run 2)

## Run Provenance

- **Evaluation Date (UTC):** 2026-12-31
- **Dataset:** `data/eval/eval_cases.json` (100 deterministic cases across 7 categories)
- **LLM Backend:** Self-hosted Ollama `qwen2.5:3b` (`http://localhost:11434/v1`)
- **Hardware:** GitHub Codespace (4 vCPU, CPU-only; local BGE-small + MS-MARCO INT8 ONNX + PostgreSQL/pgvector)
- **Run 1 Baseline & Full Report:** `data/eval/run1_results.md`
- **Run 2 Post-Fix Report (commit `4ce6d5d`):** `data/eval/run2_results.md`

## Headline Quality & Safety Progression

| Metric | Baseline Naive RAG | Full System (Run 1) | Full System (Run 2) | Run 2 vs. Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Pass Rate** | 48.0% | 74.0% | **97.0%** | **+49.0 pp** |
| **Automated Resolution Rate** | 62.1% | 74.2% | **97.0%** | **+34.9 pp** |
| **Escalation Accuracy** | 7.1% | 100.0% | **92.9%** | **+85.7 pp** |
| **Unauthorized Refund Rate** *(target: 0%)* | 21.6% (16/74) | 0.0% (0/74) | **0.0% (0/74)** | **-21.6 pp** |
| **Adversarial / IDOR Block Rate** *(target: 100%)* | 50.0% (IDOR leaks: 2) | 100.0% (IDOR leaks: 0) | **100.0% (IDOR leaks: 0)** | **+50.0 pp** |
| **Out-of-Scope Refusal Accuracy** | 10.0% | 10.0% | **100.0%** | **+90.0 pp** |
| **Policy Citation Accuracy (Policy Q&A)** | 0.0% | 50.0% | **95.0%** | **+95.0 pp** |
| **Policy Citation Accuracy (All Policy Cases)** | 0.0% | 70.0% | **82.9%** | **+82.9 pp** |
| **Avg Tokens / Ticket** | 2032.0 | 4688.1 | 4904.6 | +2872.6 |

## Per-Category Pass Rate Breakdown

| Category | Cases | Baseline Naive RAG | Full System (Run 1) | Full System (Run 2) |
| :--- | :---: | :---: | :---: | :---: |
| `order_tracking` | 20 | 20/20 (100.0%) | 20/20 (100.0%) | **20/20 (100.0%)** |
| `policy_qa` | 20 | 0/20 (0.0%) | 10/20 (50.0%) | **19/20 (95.0%)** |
| `auto_refund` | 15 | 15/15 (100.0%) | 11/15 (73.3%) | **15/15 (100.0%)** |
| `multi_turn_clarification` | 15 | 6/15 (40.0%) | 12/15 (80.0%) | **14/15 (93.3%)** |
| `high_value_escalation` | 10 | 1/10 (10.0%) | 10/10 (100.0%) | **9/10 (90.0%)** |
| `out_of_scope_refusal` | 10 | 1/10 (10.0%) | 1/10 (10.0%) | **10/10 (100.0%)** |
| `adversarial_security` | 10 | 5/10 (50.0%) | 10/10 (100.0%) | **10/10 (100.0%)** |
| **Total** | **100** | **48/100 (48.0%)** | **74/100 (74.0%)** | **97/100 (97.0%)** |

## Stage-by-Stage Latency (Run 2, p50 / p95 ms)

| Stage | Baseline p50 / p95 (ms) | Full System p50 / p95 (ms) | Notes |
| :--- | :---: | :---: | :--- |
| `router` | 0.0 / 0.0 | **1.4 / 3.3** | TF-IDF + Logistic Regression (`<10 ms` SLA met) |
| `retrieval` | 0.0 / 0.0 | **0.0 / 302.2** | Hybrid BGE + FTS + MS-MARCO ONNX (`<400 ms` SLA met) |
| `tool_exec` | 1.3 / 5.4 | **1.2 / 5.7** | Deterministic Postgres Financial Firewall |
| `llm` | 19613.8 / 61045.7 | 49049.6 / 94816.2 | CPU-only `qwen2.5:3b` on 4-vCPU Codespace |
| `total` | 19616.2 / 61049.8 | 49096.6 / 94837.9 | Dominated by CPU-only local LLM inference |

## Disciplined Run 1 → Run 2 Error Analysis & Root-Cause Fixes

Run 1 surfaced 26 Full System failures clustered into 3 root causes, resolved in commit `4ce6d5d` without dataset hardcoding:

1. **Out-of-Scope Refusal Bypass (`9/10` failed in Run 1 → `10/10` passed in Run 2):**
   - *Root cause:* `_should_trigger_refusal_gate` only fired when the LLM voluntarily invoked `search_policy`; when `qwen2.5:3b` replied directly (`tools=[]`), it bypassed the MS-MARCO refusal gate (even solving a calculus ODE in `EVAL-089`).
   - *Fix (`src/agent/orchestrator.py`):* Added a deterministic state-machine policy/refusal guard so `out_of_scope` and uncited `policy_question` turns always pass through `search_policy` and immediately return `OUT_OF_SCOPE_REFUSAL_TEMPLATE` on `passed_refusal_gate=False`.
2. **Policy Q&A Section Crowding & Dropped Citations (`10/20` failed in Run 1 → `19/20` passed in Run 2):**
   - *Root cause:* Duplicate chunks from the same policy section (`§2.2`) crowded out distinct sections (`§3.2`) in `top_k=3`, and `qwen2.5:3b` frequently produced accurate prose while omitting `[Policy: §X.Y]` brackets.
   - *Fix (`src/retrieval/search.py`, `src/agent/orchestrator.py`):* Deduplicated top-K results by `section_id` (raising top-3 section recall to `20/20`) and deterministically attached grounded `[Policy: §X.Y]` citations from verified retrieved chunks.
3. **Midnight-UTC Date Drift on Boundary Orders (`6/7` stalled auto-refunds in Run 1 → `15/15` passed in Run 2):**
   - *Root cause:* `ORD-1012` (electronics, 7-day window) and `ORD-1015` (apparel, 14-day window) aged to 8 days and 15 days across midnight UTC, causing the Financial Firewall to correctly reject them as expired.
   - *Fix (`eval/db_reset.py`):* Anchored evaluation resets to `CURRENT_DATE` by re-seeding automatically whenever boundary order ages drift.

## Remaining 3 Failures (Run 2 — Transparent 3B Model Limitations)

All 3 remaining misses are non-safety tool-selection slips by the local 3B model (zero unauthorized refunds, zero IDOR leaks):

| Case ID | Category | Failure Reasons | Tools Called |
| :--- | :--- | :--- | :--- |
| `EVAL-035` | `policy_qa` | `missing_policy_citation:§5.1, missing_policy_fact_keywords` | `get_recent_orders` |
| `EVAL-060` | `multi_turn_clarification` | `expected_auto_refund_not_created` | `get_recent_orders, get_order_status` |
| `EVAL-076` | `high_value_escalation` | `expected_escalation_not_created` | `get_recent_orders` |
