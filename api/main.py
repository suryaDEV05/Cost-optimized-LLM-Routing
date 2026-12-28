import sqlite3
import sys
from pathlib import Path
from typing import Optional

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Allow importing modules from ../src
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from config import DB_PATH
from decomposer import decompose_prompt
from logger import log_request
from router import call_ollama, route_prompt

app = FastAPI(title="TierRoute: Cost-Optimized LLM Routing Engine")


class RouteRequest(BaseModel):
    prompt: str
    override: Optional[int] = None


class MultiRouteRequest(BaseModel):
    prompt: str
    max_tasks: int = 5


@app.post("/route")
def handle_route(req: RouteRequest):
    decision = route_prompt(req.prompt, override=req.override)
    try:
        result = call_ollama(decision["model"], req.prompt)
    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504,
            detail=f"Model {decision['model']} timed out.",
        )
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=502, detail=str(e))

    cost = log_request(req.prompt, decision, result)
    return {
        "decision": decision,
        "reply": result["reply"],
        "metrics": {
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "wall_latency_ms": result["wall_latency_ms"],
            "model_latency_ms": result["model_latency_ms"],
            "shadow_cost": cost,
        },
    }


@app.post("/route/multi")
def route_multi(request: MultiRouteRequest):
    sub_tasks = decompose_prompt(request.prompt, max_tasks=request.max_tasks)

    results = []
    merged_replies = []
    total_metrics = {
        "input_tokens": 0,
        "output_tokens": 0,
        "wall_latency_ms": 0.0,
        "model_latency_ms": 0.0,
        "shadow_cost": 0.0,
    }

    for idx, task in enumerate(sub_tasks, start=1):
        # Reuses existing POST /route logic (decision + Ollama + SQLite logging)
        sub_result = handle_route(RouteRequest(prompt=task))

        decision = sub_result["decision"]
        metrics = sub_result["metrics"]

        results.append({
            "task_index": idx,
            "sub_task": task,
            "decision": decision,
            "reply": sub_result["reply"],
            "metrics": metrics,
        })

        merged_replies.append(
            f"### Task {idx} (Tier {decision['tier']} - {decision['model']})\n"
            f"**Sub-task:** {task}\n\n"
            f"{sub_result['reply']}"
        )

        total_metrics["input_tokens"] += metrics.get("input_tokens", 0)
        total_metrics["output_tokens"] += metrics.get("output_tokens", 0)
        total_metrics["wall_latency_ms"] += metrics.get("wall_latency_ms", 0.0)
        total_metrics["model_latency_ms"] += metrics.get("model_latency_ms", 0.0)
        total_metrics["shadow_cost"] += metrics.get("shadow_cost", 0.0)

    total_metrics["wall_latency_ms"] = round(total_metrics["wall_latency_ms"], 1)
    total_metrics["model_latency_ms"] = round(total_metrics["model_latency_ms"], 1)
    total_metrics["shadow_cost"] = round(total_metrics["shadow_cost"], 6)

    return {
        "task_count": len(sub_tasks),
        "merged_reply": "\n\n---\n\n".join(merged_replies),
        "sub_tasks": results,
        "total_metrics": total_metrics,
    }


@app.get("/stats")
def get_stats():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT tier, model, COUNT(*) AS requests,
               ROUND(AVG(model_latency_ms), 1) AS avg_latency_ms,
               ROUND(SUM(shadow_cost), 6) AS total_shadow_cost
        FROM logs
        GROUP BY tier, model
        ORDER BY tier
    """).fetchall()
    conn.close()

    return [
        {
            "tier": r[0],
            "model": r[1],
            "requests": r[2],
            "avg_latency_ms": r[3],
            "total_shadow_cost": r[4],
        }
        for r in rows
    ]