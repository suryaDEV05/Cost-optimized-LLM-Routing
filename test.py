import time
import requests


url="http://localhost:11434/api/chat"
payload={
    "model":"llama3.2:3b",
    "keep_alive":"30m",
    "messages":[
        {
            "role":"user",
            "content":"Hello, how are you?"
        }
    ],
    "stream":False,
}

start = time.time()
response = requests.post(url, json=payload)
latency_ms = (time.time() - start) * 1000

data = response.json()
print("Reply:", data["message"]["content"])
print("Latency (ms):", latency_ms)
print("Status Code:", response.status_code)
print("Response Headers:", response.headers)
print("input tokens:", data.get("prompt_eval_count"))
print("output tokens:", data.get("eval_count"))
print("Keys:", list(data.keys()))
print("Load (ms):", data.get("load_duration", 0) / 1_000_000)
print("Total (ms):", data.get("total_duration", 0) / 1_000_000)