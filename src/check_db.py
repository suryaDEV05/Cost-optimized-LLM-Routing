import sqlite3

from config import DB_PATH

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

for r in rows:
    print(f"Tier {r[0]} ({r[1]}) | Requests: {r[2]} | Avg Latency: {r[3]} ms | Total Cost: ${r[4]}")