import sqlite3
from datetime import datetime
from pathlib import Path

from config import MODEL

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "router_logs.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            prompt TEXT,
            tier INTEGER,
            model TEXT,
            confidence REAL,
            reason TEXT,
            input_tokens INTEGER,
            output_tokens INTEGER,
            wall_latency_ms REAL,
            model_latency_ms REAL,
            shadow_cost REAL
        )
    """)
    conn.commit()
    conn.close()


def calculate_shadow_cost(tier: int, input_tokens: int, output_tokens: int) -> float:
    in_rate = MODEL[tier].get("input_cost_per_1k", 0.0)
    out_rate = MODEL[tier].get("output_cost_per_1k", 0.0)
    cost = (input_tokens / 1000) * in_rate + (output_tokens / 1000) * out_rate
    return round(cost, 6)


def log_request(prompt: str, decision: dict, result: dict):
    init_db()
    cost = calculate_shadow_cost(
        decision["tier"],
        result["input_tokens"],
        result["output_tokens"],
    )
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO logs (
            timestamp, prompt, tier, model, confidence, reason,
            input_tokens, output_tokens, wall_latency_ms, model_latency_ms, shadow_cost
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(timespec="seconds"),
        prompt,
        decision["tier"],
        decision["model"],
        decision["confidence"],
        decision["reason"],
        result["input_tokens"],
        result["output_tokens"],
        result["wall_latency_ms"],
        result["model_latency_ms"],
        cost,
    ))
    conn.commit()
    conn.close()
    return cost