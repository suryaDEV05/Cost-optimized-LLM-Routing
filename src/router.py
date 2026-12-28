import time
from typing import Optional
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from config import MODEL, CONFIDENCE_THRESHOLD, OLLAMA_CHAT_URL, DATASET_PATH
from logger import log_request

# 1. Load your 40-row balanced dataset (works from any directory)
df = pd.read_csv(DATASET_PATH)

# 2. Build a TF-IDF + Logistic Regression pipeline
model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    LogisticRegression(C=5.0),
)
model.fit(df["prompt"], df["label"])


def route_prompt(prompt: str, override: Optional[int] = None) -> dict:
    if override in (0, 1):
        return {
            "tier": override,
            "model": MODEL[override]["name"],
            "confidence": 1.0,
            "reason": f"Manual override forced Tier {override} selection.",
        }

    probs = model.predict_proba([prompt])[0]
    pred = int(model.predict([prompt])[0])
    confidence = float(max(probs))

    if confidence < CONFIDENCE_THRESHOLD:
        return {
            "tier": 1,
            "model": MODEL[1]["name"],
            "confidence": round(confidence, 2),
            "reason": f"Confidence {confidence:.2f} below threshold {CONFIDENCE_THRESHOLD}. Defaulting to Tier 1.",
        }

    return {
        "tier": pred,
        "model": MODEL[pred]["name"],
        "confidence": round(confidence, 2),
        "reason": f"Predicted Tier {pred} with confidence {confidence:.2f}.",
    }


def call_ollama(model_name: str, prompt: str) -> dict:
    # Keep Tier 1 smaller so it finishes before timeout; lower context saves RAM/VRAM
    is_deepseek_r1 = "deepseek-r1" in model_name.lower()

    payload = {
        "model": model_name,
        "keep_alive": "15m",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "num_predict": 768 if is_deepseek_r1 else 512,
            "num_ctx": 2048,
        },
    }

    # Skip slow internal <think> loops on newer Ollama versions
    if is_deepseek_r1:
        payload["think"] = False

    print(f"Calling {model_name}...")
    start = time.time()
    response = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=180)
    response.raise_for_status()
    wall_ms = (time.time() - start) * 1000

    data = response.json()
    message = data.get("message", {})
    reply = (message.get("content") or "").strip()

    # Fallback if Ollama still put everything into thinking tokens
    if not reply and message.get("thinking"):
        reply = message["thinking"].strip()

    return {
        "reply": reply,
        "input_tokens": data.get("prompt_eval_count", 0),
        "output_tokens": data.get("eval_count", 0),
        "wall_latency_ms": round(wall_ms, 1),
        "model_latency_ms": round(data.get("total_duration", 0) / 1_000_000, 1),
    }

if __name__ == "__main__":
    test_prompts = [
        "Fix the spelling in: I am lerning pyhton.",
        "Design a SQL database schema for a hospital system.",
    ]

    for p in test_prompts:
        decision = route_prompt(p)
        print(f"\nPrompt: {p}")
        print("Decision:", decision)
        try:
        # Call Ollama and save to SQLite
            result = call_ollama(decision["model"], p)
            cost = log_request(p, decision, result)
            print(
                f"Tokens: {result['input_tokens']} in / {result['output_tokens']} out | "
                f"Latency: {result['model_latency_ms']} ms | Shadow Cost: ${cost}"
            )
        except requests.exception.Timeout:
            print(f"Request to {decision['model']} exceeded 300s timeout.")