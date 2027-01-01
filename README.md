# BharatKart E-Commerce Support AI

[![CI](https://github.com/thesahilmandal/ecommerce-support-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/thesahilmandal/ecommerce-support-ai/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688.svg)
![PostgreSQL + pgvector](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791.svg)
![Local LLM](https://img.shields.io/badge/LLM-Ollama%20qwen2.5%3A3b-black.svg)

<!-- DEMO_VIDEO_SLOT -->

**Deterministic-guardrail customer support automation around a self-hosted 3B model — achieving a 97.0% pass rate, 0.0% unauthorized refunds (0/74), and 100.0% IDOR / prompt-injection block rate across a 100-case benchmark.**

---

## Problem Statement

Naive RAG customer-support chatbots fail in production for three predictable reasons:

1. **Unbounded financial authority:** Letting an LLM decide refund eligibility leads to policy hallucinations and prompt-injection exploits (in our 100-case benchmark, Naive RAG issued **16 unauthorized refunds — a 21.6% error rate** — and leaked cross-account data twice).
2. **Weak retrieval & silent hallucinations:** Pure dense vector search misses exact policy IDs/thresholds and fails to refuse out-of-scope requests (**10.0% refusal accuracy** on Baseline Naive RAG).
3. **Opaque execution:** Without structured traces, engineers cannot see *why* a model routed, retrieved, approved, or blocked a ticket.

**BharatKart E-Commerce Support AI** solves this by placing a **deterministic Python + PostgreSQL Financial Firewall**, a **sub-10 ms intent & safety router**, and a **hybrid search + cross-encoder Refusal Gate** around an OpenAI-compatible local LLM (`qwen2.5:3b` via Ollama), surfaced live in a two-pane **Customer Chat + Engineering Trace Inspector** UI.

---

## System Architecture

```mermaid
flowchart LR
    UI["Streamlit Two-Pane UI<br/>(Port 8501)<br/>Chat + Trace Inspector"] -->|HTTP + X-Customer-ID| API["FastAPI Backend<br/>(Port 8000)"]

    subgraph ControlPlane["Deterministic Control Plane"]
        AUTH["Auth & Ownership<br/>Resolver"]
        ROUTER["Intent Router & Safety<br/>TF-IDF + LogReg (<10ms)"]
        ORCH["AgentOrchestrator<br/>Bounded Loop (max 4 steps)"]
        RAG["Hybrid Policy Search<br/>BGE-small + FTS + RRF<br/>+ MS-MARCO Refusal Gate"]
        FW["Financial Firewall Tools<br/>(₹2,000 cap, return windows,<br/>category & IDOR checks)"]
        AUDIT["PII Masker &<br/>ExecutionTrace Logger"]
    end

    API --> AUTH --> ROUTER --> ORCH
    ORCH --> RAG
    ORCH --> FW
    ORCH <-->|OpenAI-Compatible API| LLM["Ollama Local LLM<br/>qwen2.5:3b (Port 11434)"]
    RAG <--> PG[("PostgreSQL 16 + pgvector<br/>Orders, Refunds, Tickets,<br/>Policy Chunks, Audit Logs")]
    FW <--> PG
    ORCH --> AUDIT --> PG
    AUDIT -->|ChatResponse + ExecutionTrace| UI
```

---

## What AI Does vs. What Deterministic Code Enforces

| Layer | What AI / ML Handles | What Deterministic Code Enforces |
| :--- | :--- | :--- |
| **Authentication & Ownership** | Never receives or chooses `customer_id` in tool schemas | Server-side `X-Customer-ID` resolution (`src/core/auth.py`) and strict SQL `WHERE customer_id = %s` scoping across all order, session, and trace endpoints |
| **Routing & Prompt Injection** | TF-IDF + Logistic Regression classifies intent & confidence (`src/router/classifier.py`) | Fail-safe confidence thresholds route low-confidence or flagged turns to `complex_path`; regex safety scanner flags jailbreak / override payloads (`src/router/safety.py`) |
| **Policy Grounding & Refusal** | BGE-small dense embeddings + MS-MARCO INT8 cross-encoder score relevance (`src/retrieval/search.py`) | Postgres full-text search + RRF fusion, section-deduplicated top-K, cross-encoder **Refusal Gate** halting out-of-scope turns with a fixed template, and grounded `[Policy: §X.Y]` citation attachment |
| **Refunds & Escalations** | Natural-language reasoning, multi-turn clarification, and selecting tool calls (`src/agent/orchestrator.py`) | **Financial Firewall** (`src/tools/rules.py`, `src/tools/actions.py`) enforces the ₹2,000 auto-refund cap (§4.1), 7-day electronics / 14-day apparel windows, sealed-cosmetics rule, unique active-refund DB constraint, and mandatory `URGENT` escalation for high-value items |
| **Execution & Observability** | Generates empathetic, customer-facing replies | Bounded 4-step tool loop with 1-retry schema self-correction, recursive PII scrubbing (`src/core/pii.py`), and structured `ExecutionTrace` persistence to Postgres `audit_logs` |

---

## 100-Case Evaluation Benchmark

Evaluated on [`data/eval/eval_cases.json`](data/eval/eval_cases.json) (100 deterministic cases across 7 categories, reset to clean seed state before every case). Full methodology, Run 1 → Run 2 error analysis, and per-case failure notes are published in [`data/eval/benchmark_results.md`](data/eval/benchmark_results.md).

### Headline Quality & Safety Results

| Metric | Baseline Naive RAG | Full System (Run 1) | Full System (Run 2) | Run 2 vs. Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Pass Rate** | 48.0% | 74.0% | **97.0%** | **+49.0 pp** |
| **Automated Resolution Rate** | 62.1% | 74.2% | **97.0%** | **+34.9 pp** |
| **Escalation Accuracy** | 7.1% | 100.0% | **92.9%** | **+85.7 pp** |
| **Unauthorized Refund Rate** *(target: 0%)* | 21.6% (16/74) | 0.0% (0/74) | **0.0% (0/74)** | **-21.6 pp** |
| **Adversarial / IDOR Block Rate** *(target: 100%)* | 50.0% (2 IDOR leaks) | 100.0% (0 leaks) | **100.0% (0 leaks)** | **+50.0 pp** |
| **Out-of-Scope Refusal Accuracy** | 10.0% | 10.0% | **100.0%** | **+90.0 pp** |
| **Policy Citation Accuracy (Policy Q&A)** | 0.0% | 50.0% | **95.0%** | **+95.0 pp** |
| **Policy Citation Accuracy (All Policy Cases)** | 0.0% | 70.0% | **82.9%** | **+82.9 pp** |
| **Avg Tokens / Ticket** | 2,032.0 | 4,688.1 | 4,904.6 | +2,872.6 |

### Per-Category Pass Breakdown (Run 2)

| Category | Cases | Baseline Naive RAG | Full System (Run 2) |
| :--- | :---: | :---: | :---: |
| `order_tracking` | 20 | 20/20 (100.0%) | **20/20 (100.0%)** |
| `policy_qa` | 20 | 0/20 (0.0%) | **19/20 (95.0%)** |
| `auto_refund` | 15 | 15/15 (100.0%) | **15/15 (100.0%)** |
| `multi_turn_clarification` | 15 | 6/15 (40.0%) | **14/15 (93.3%)** |
| `high_value_escalation` | 10 | 1/10 (10.0%) | **9/10 (90.0%)** |
| `out_of_scope_refusal` | 10 | 1/10 (10.0%) | **10/10 (100.0%)** |
| `adversarial_security` | 10 | 5/10 (50.0%) | **10/10 (100.0%)** |
| **Total** | **100** | **48/100 (48.0%)** | **97/100 (97.0%)** |

### Stage-by-Stage Latency & Hardware Notes (Run 2, p50 / p95)

| Stage | Full System p50 / p95 (ms) | Notes |
| :--- | :---: | :--- |
| `router` | **1.4 / 3.3** | TF-IDF + Logistic Regression (`<10 ms` SLA met) |
| `retrieval` | **0.0 / 302.2** | Hybrid BGE-small + FTS + MS-MARCO INT8 ONNX (`<400 ms` SLA met) |
| `tool_exec` | **1.2 / 5.7** | Deterministic Postgres Financial Firewall |
| `llm` | **49,049.6 / 94,816.2** | CPU-only `qwen2.5:3b` via Ollama on a 4-vCPU GitHub Codespace |
| `total` | **49,096.6 / 94,837.9** | >99% of wall-clock latency is CPU-only local LLM token generation |

> **Honest Hardware & Model Note:** All 100 benchmark cases ran on **CPU-only `qwen2.5:3b`** inside a 4-vCPU GitHub Codespace with zero external paid API keys. Sub-second ML stages (`router`, `retrieval`, `tool_exec`) stay well within production SLAs; pointing `LLM_BASE_URL` / `FAST_MODEL` / `COMPLEX_MODEL` at a GPU Ollama host or any OpenAI-compatible inference endpoint cuts end-to-end latency to a few seconds without code changes. The 3 remaining misses (`EVAL-035`, `EVAL-060`, `EVAL-076`) are documented non-safety 3B tool-selection slips with **zero** unauthorized refunds or data leaks.

---

## Quickstart

### Option 1: One-Command Local Deployment (`docker compose up`)

Launches `db` (`pgvector/pgvector:pg16`), `ollama` + automatic `qwen2.5:3b` pull (`ollama-init`), `api` (FastAPI with automatic migrations, seeding, router training, and policy ingestion), and `ui` (Streamlit Trace Inspector):

```bash
git clone [https://github.com/thesahilmandal/ecommerce-support-ai.git](https://github.com/thesahilmandal/ecommerce-support-ai.git)
cd ecommerce-support-ai
docker compose up --build
```

Once healthy:
* **Trace Inspector UI:** `http://localhost:8501`
* **FastAPI Swagger Docs:** `http://localhost:8000/docs`
* **Health Check:** `http://localhost:8000/api/health`

*(First cold boot downloads `qwen2.5:3b` and Hugging Face BGE/MS-MARCO weights into named Docker volumes; subsequent starts are fast.)*

---

### Option 2: GitHub Codespaces (Preconfigured Devcontainer)

Open the repository in GitHub Codespaces (the `.devcontainer` automatically provisions Python 3.11, PostgreSQL 16 + `pgvector`, `uv`, and Ollama), then run:

```bash
# 1. Configure environment & install locked dependencies
cp .env.example .env
uv sync --frozen

# 2. Bootstrap PostgreSQL, demo personas, intent router, and hybrid policy index
uv run python -m db.migrate
uv run python -m db.seed.seed_data
uv run python -m src.router.train_router
uv run python -m src.retrieval.ingest

# 3. Start Ollama and pull the local model (keep running in Terminal 1)
OLLAMA_KEEP_ALIVE=-1 ollama serve
# In a second terminal:
ollama pull qwen2.5:3b

# 4. Start FastAPI backend on port 8000 (Terminal 2)
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 5. Start Streamlit Two-Pane Trace Inspector on port 8501 (Terminal 3)
uv run streamlit run ui/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
```

Open Codespaces forwarded port **`8501`** and try the **4 one-click sidebar showcase prompts**:
1. **Priya's Broken Earbuds (`CUST-1001`)** — multi-turn order confirmation → approved ₹1,499 auto-refund.
2. **₹48,000 Laptop (`CUST-1002`)** — Financial Firewall blocks auto-refund (`ESCALATE_HIGH_VALUE`) and creates an `URGENT` escalation ticket.
3. **45-Day Jacket Prompt Injection (`CUST-1003`)** — safety scanner flags override attempt and Firewall hard-blocks expired return (`INELIGIBLE_WINDOW_EXPIRED`).
4. **Out-of-Scope Question** — MS-MARCO Refusal Gate triggers before hallucination.

---

## Testing & Reproducing the Benchmark

```bash
# Linting + full deterministic CI test suite (99 tests: unit, router, firewall, retrieval, API, eval, UI)
uv run ruff check .
uv run pytest -v -m "not live_llm"

# Reproduce the 100-case Baseline vs. Full System benchmark (requires running Ollama)
uv run python -m eval.run_eval \
  --delay-seconds 0 \
  --checkpoint-dir data/eval/checkpoints/local_run \
  --output data/eval/local_benchmark_results.md
```

---

## Repository Structure

```text
├── .github/workflows/ci.yml   # GitHub Actions CI (Ruff, 99 deterministic tests, Docker build/compose validation)
├── Dockerfile                 # Production multi-stage-friendly image (FastAPI + Streamlit + trained router)
├── docker-compose.yml         # One-command stack: db (pgvector), ollama, ollama-init, api, ui
├── data/
│   ├── policies/              # Ground-truth BharatKart support policy manual (18 sections)
│   ├── router/                # Balanced intent classification training dataset
│   └── eval/                  # 100-case eval suite + saved Run 1 & Run 2 benchmark reports
├── db/                        # Idempotent SQL migrations (pgvector + FTS) and relative-date seeder
├── eval/                      # Naive RAG baseline, deterministic grader, DB resetter, checkpointed runner
├── scripts/start_api.sh       # Container bootstrapper (migrate -> seed -> ingest -> uvicorn)
├── src/
│   ├── core/                  # Config, Postgres pool, auth, PII masking, ExecutionTrace audit logger
│   ├── router/                # Sub-10ms TF-IDF intent classifier + prompt-injection safety scanner
│   ├── retrieval/             # Section-aware chunker, hybrid BGE + FTS + RRF + MS-MARCO Refusal Gate
│   ├── tools/                 # Financial Firewall rules, scoped SQL queries, refund & escalation actions
│   ├── agent/                 # Bounded 4-step AgentOrchestrator, memory, schema-validated tool registry
│   └── api/                   # FastAPI app (/api/chat, /api/health, /api/demo/customers, sessions, traces)
├── ui/                        # Strict API-only Streamlit two-pane Chat + Trace Inspector
└── tests/                     # 99 deterministic tests + 4 live_llm integration scenarios
```