from pathlib import Path
#the folder paths
BASE_DIR=Path(__file__).resolve().parent.parent
DATA_DIR=BASE_DIR/'data'
DB_PATH=DATA_DIR/'router_logs.db'
DATASET_PATH=DATA_DIR/'prompts_dataset.csv'
#local ollama servers endpoints
OLLAMA_BASE_URL='http://localhost:11434'
OLLAMA_CHAT_URL= f"{OLLAMA_BASE_URL}/api/chat"

MODEL ={

    0:{
        "name":"llama3.2:3b",
        "tier_label":"Tier 0 (fast/Local)",
        "input_cost_per_1k": 0.00,
        "output_cost_per_1k": 0.00,
    },
    1:{
        "name":"deepseek-r1:8b",
        "tier_label":"Tier 1 (Strong/Reasoning)",
        "input_cost_per_1k": 0.0025,
        "output_cost_per_1k": 0.0100,
    },
}

CONFIDENCE_THRESHOLD = 0.65