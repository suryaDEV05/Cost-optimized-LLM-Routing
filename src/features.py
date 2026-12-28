import csv
import re
import pandas as pd

CODE_MATH_KEYWORDS=["debug", "math", "numpy", "pandas", "scipy", "sympy", "statistics", "matplotlib", "seaborn", "plotly", "sklearn", "tensorflow", "keras", "pytorch", "api", "design", "index", "race condition", "algorithm", "fastapi", "function", "method", "object", "class", "variable", "loop", "conditional", "exception", "threading", "multiprocessing", "concurrency", "parallelism", "data structure", "queue", "stack", "list", "array", "dictionary", "set", "string", "integer", "float", "boolean", "operator", "input/output", "file handling", "error handling", "data analysis", "data visualization", "machine learning", "deep learning", "natural language processing", "image processing", "time complexity", "space complexity", "big O notation"]

MULTIPART_KEYWORDS=["then", "after that", "next", "subsequently", "following that", "in the next step", "afterwards", "later on", "in the following step", "as a result", "consequently", "therefore", "thus", "hence", "accordingly",";", "and also"]

def extract_features(prompt: str) -> dict:
    text=prompt.lower()
    words=text.split()
    has_code_or_math=int(any(re.search(rf"\b{re.escape(kw)}\b", text)for kw in CODE_MATH_KEYWORDS))
    has_multipart=int(any(kw in text for kw in MULTIPART_KEYWORDS))
    return {
        "word_count": len(words),
        "char_count": len(text),
        "has_code_or_math": has_code_or_math,
        "has_multipart": has_multipart
    }
def build_feature_table(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    feature_rows = df["prompt"].apply(extract_features).tolist()
    features_df = pd.DataFrame(feature_rows)
    return pd.concat([df, features_df], axis=1)

if __name__ == "__main__":
    result = build_feature_table("data/prompts_dataset.csv")
    print(result[["label", "word_count", "char_count", "has_code_or_math", "has_multipart"]])