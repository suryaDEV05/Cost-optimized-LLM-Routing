import sqlite3
import sys
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests

# Allow importing modules from ../src
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from config import DB_PATH
from router import route_prompt, call_ollama
from logger import log_request

app = FastAPI(title="TierRoute: Cost-Optimized LLM Routing Engine")


class RouteRequest(BaseModel):
    prompt: str
    override: Optional[int] = None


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