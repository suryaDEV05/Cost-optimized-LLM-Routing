# TierRoute: Cost-Optimized LLM Routing Engine

A confidence-gated, dual-tier LLM routing service built with **Python**, **Scikit-learn**, **FastAPI**, **Ollama**, and **SQLite**. TierRoute classifies incoming prompts locally, routes simple tasks to a fast lightweight model (**Tier 0**), and escalates complex or low-confidence tasks to a stronger reasoning model (**Tier 1**) while logging latency, token usage, and simulated cloud shadow costs.

## Architecture

1. **Ingestion & Override Layer** — Accepts a prompt via `POST /route` (or CLI) with an optional manual `override` (`0` or `1`).
2. **Feature Extraction & ML Routing Brain** — `TfidfVectorizer(ngram_range=(1, 2))` + `LogisticRegression(C=5.0)` trained on a 40-row balanced dataset (`data/prompts_dataset.csv`).
3. **Confidence Gate & Safety Fallback** — Uses a `0.65` confidence threshold. Any prediction below `0.65` automatically escalates to **Tier 1** (`deepseek-r1:8b`).
4. **Execution Engine (Local Ollama)** — Dispatches requests to:
   - **Tier 0 (`llama3.2:3b`)** — Fast local tasks (`$0.00` input / `$0.00` output per 1K tokens).
   - **Tier 1 (`deepseek-r1:8b`)** — Complex reasoning tasks (shadow pricing: `$0.0025` input / `$0.0100` output per 1K tokens).
5. **Telemetry & Persistence** — Logs tokens, wall-clock vs. model latency, routing reason, and shadow cost to SQLite (`data/router_logs.db`).

**Shadow Cost Formula:**
```text
shadow_cost = (input_tokens / 1000) * input_cost_per_1k + (output_tokens / 1000) * output_cost_per_1k
llm-cost-router/
├── api/
│   └── main.py                    # FastAPI app (/route and /stats endpoints)
├── data/
│   ├── prompts_dataset.csv        # 40 balanced rows (20 Simple, 20 Complex)
│   └── router_logs.db             # SQLite telemetry database
├── src/
│   ├── config.py                  # Paths, Ollama URL, model configs, threshold (0.65)
│   ├── features.py                # Earlier manual feature extractor
│   ├── train.py                   # Baseline Logistic Regression training script
│   ├── router.py                  # TF-IDF + LR pipeline, safety gate & Ollama client
│   ├── logger.py                  # SQLite logging & shadow cost calculation
│   └── check_db.py                # Quick CLI summary of logged metrics
├── requirements.txt
└── README.md

# 1. Pull local models (one-time)
ollama pull llama3.2:3b
ollama pull deepseek-r1:8b

# 2. Activate virtual environment & install dependencies
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Start the FastAPI server
python -m uvicorn api.main:app --reload

python src/router.py      # Run end-to-end routing test on sample prompts
python src/check_db.py    # Print per-tier request count, avg latency & total cost