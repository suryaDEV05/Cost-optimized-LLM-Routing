# TierRoute: Cost-Optimized LLM Routing Engine

**TierRoute** is a local-first, confidence-gated LLM routing engine built with **FastAPI**, **scikit-learn**, **Ollama**, **SQLite**, and **Streamlit**. It automatically routes simple prompts to a fast, lightweight model (**Tier 0: `llama3.2:3b`**) and complex prompts to a stronger instruct model (**Tier 1: `qwen2.5:7b`**), while logging latency, token usage, and estimated shadow costs for every request.

---

## Key Features

- **Confidence-Gated ML Routing:** Uses a TF-IDF + Logistic Regression pipeline with a **0.65 confidence threshold** to balance cost and answer quality. Low-confidence predictions safely escalate to Tier 1.
- **Zero-Overhead Prompt Decomposition (`POST /route/multi`):** Rule-based regex splitting (`src/decomposer.py`) breaks multi-part prompts (lists, semicolons, conjunctions) into independent sub-tasks without making an extra LLM call.
- **FastAPI REST Backend:** Exposes `POST /route`, `POST /route/multi`, and `GET /stats` with clean Pydantic schemas, manual tier overrides, and timeout handling.
- **SQLite Telemetry & Shadow Cost Tracking:** Logs input/output tokens, wall & model latency, routing decisions, and estimated API shadow costs to a local SQLite database (`data/router_logs.db`).
- **Interactive Streamlit Dashboard:** Provides a live UI (`dashboard/app.py`) to test both single and multi-part routing, inspect per-task breakdowns, and visualize latency and estimated savings vs. an all-Tier-1 baseline.

---

## Model Tiers

| Tier | Model (Ollama) | Purpose | Typical Workload |
| :--- | :--- | :--- | :--- |
| **Tier 0** | `llama3.2:3b` | Fast & low-cost | Spelling/grammar fixes, summaries, simple Q&A, rewrites |
| **Tier 1** | `qwen2.5:7b` | Stronger instruction-following | SQL schema design, code generation, multi-step reasoning |

> **Design Note — Migration from `deepseek-r1:8b` to `qwen2.5:7b`:** Tier 1 initially ran `deepseek-r1:8b`, but local reasoning-token (`<think>`) overhead caused high latency (~150s+) and frequent timeouts or truncated replies under `num_predict` caps. Switching to `qwen2.5:7b` (plus `keep_alive: "15m"` and `num_ctx: 2048`) eliminated reasoning-loop bottlenecks and delivered consistent, fast responses. Historical `deepseek-r1:8b` rows remain intact in SQLite under `tier = 1`.

---

## Project Structure

```text
Cost-optimized-LLM-Routing/
├── api/
│   └── main.py              # FastAPI app (/route, /route/multi, /stats)
├── dashboard/
│   └── app.py               # Streamlit live demo & telemetry dashboard
├── data/
│   ├── prompts_dataset.csv  # Balanced dataset for router training
│   └── router_logs.db       # Local SQLite telemetry DB (gitignored)
├── src/
│   ├── config.py            # Paths, Ollama URL, model configs, threshold (0.65)
│   ├── decomposer.py        # Rule-based splitter for multi-part prompts
│   ├── features.py          # Earlier manual feature extractor
│   ├── train.py             # Baseline Logistic Regression training script
│   ├── router.py            # TF-IDF + LR pipeline, safety gate & Ollama client
│   ├── logger.py            # SQLite logging & shadow cost calculation
│   └── check_db.py          # CLI summary of logged metrics
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Prerequisites
- Python **3.10+** (tested on Python 3.12)
- [Ollama](https://ollama.com/) installed and running locally

Pull the two local models:
```powershell
ollama pull llama3.2:3b
ollama pull qwen2.5:7b
```

### 2. Install Dependencies
```powershell
git clone [https://github.com/suryaDEV05/Cost-optimized-LLM-Routing.git](https://github.com/suryaDEV05/Cost-optimized-LLM-Routing.git)
cd Cost-optimized-LLM-Routing

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Run FastAPI Backend
```powershell
python -m uvicorn api.main:app --reload
```
Interactive Swagger UI is available at **`http://127.0.0.1:8000/docs`**.

### 4. Run Streamlit Dashboard (second terminal)
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/app.py
```
The dashboard opens at **`http://localhost:8501`**.

---

## API Endpoints

### `POST /route`
Routes a single prompt to Tier 0 or Tier 1, calls Ollama, logs metrics to SQLite, and returns the reply with telemetry.

**Request:**
```json
{
  "prompt": "Fix the spelling in: I am lerning pyhton.",
  "override": null
}
```
*(Optional `override`: `0` to force Tier 0, `1` to force Tier 1.)*

**Response (`200 OK`):**
```json
{
  "decision": {
    "tier": 0,
    "model": "llama3.2:3b",
    "confidence": 0.78,
    "reason": "Predicted Tier 0 with confidence 0.78."
  },
  "reply": "The corrected spelling is:\n\nI am learning Python.",
  "metrics": {
    "input_tokens": 37,
    "output_tokens": 10,
    "wall_latency_ms": 1420.5,
    "model_latency_ms": 1280.2,
    "shadow_cost": 0.0
  }
}
```

### `POST /route/multi`
Decomposes a multi-part prompt into independent sub-tasks using `src/decomposer.py`, routes each sub-task independently through `POST /route`, logs each call to SQLite, and returns both per-task breakdowns and a merged reply.

**Supported split patterns:**
- Numbered or bulleted lists (`1.`, `2.`, `-`, `*`)
- Semicolons (`;`) and transition conjunctions (`also`, `and also`, `and then`, `additionally`)
- Multi-sentence prompts with distinct clauses (single-task prompts pass through untouched)

**Request:**
```json
{
  "prompt": "Fix the spelling in: I am lerning pyhton; also design a SQL database schema for a hospital system.",
  "max_tasks": 5
}
```

**Response (`200 OK`):**
```json
{
  "task_count": 2,
  "merged_reply": "### Task 1 (Tier 0 - llama3.2:3b)\n...\n\n---\n\n### Task 2 (Tier 1 - qwen2.5:7b)\n...",
  "sub_tasks": [
    {
      "task_index": 1,
      "sub_task": "Fix the spelling in: I am lerning pyhton",
      "decision": { "tier": 0, "model": "llama3.2:3b", "confidence": 0.78 },
      "reply": "I am learning Python",
      "metrics": { "input_tokens": 37, "output_tokens": 10, "shadow_cost": 0.0 }
    },
    {
      "task_index": 2,
      "sub_task": "design a SQL database schema for a hospital system.",
      "decision": { "tier": 1, "model": "qwen2.5:7b", "confidence": 0.80 },
      "reply": "CREATE TABLE patients (...);",
      "metrics": { "input_tokens": 13, "output_tokens": 240, "shadow_cost": 0.00243 }
    }
  ],
  "total_metrics": {
    "input_tokens": 50,
    "output_tokens": 250,
    "wall_latency_ms": 18420.3,
    "model_latency_ms": 17910.1,
    "shadow_cost": 0.00243
  }
}
```

### `GET /stats`
Returns aggregated request counts, average model latency, and total shadow cost grouped by `tier` and `model`.

---

## Code Quality & Security Checks

Run locally with dev tools (`ruff` and `pip-audit`):
```powershell
ruff check src/ api/ dashboard/
pip-audit -r requirements.txt
git ls-files | Select-String "\.env|\.db|secret|key|token"
```

---

## Roadmap
- Add `pytest` unit tests for `src/decomposer.py` and `src/router.py`.
- Add parallel async execution for independent sub-tasks in `POST /route/multi`.
- Support optional cloud API fallback for Tier 1 alongside local Ollama.