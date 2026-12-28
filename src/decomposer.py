import re
from typing import List

# Patterns that commonly separate distinct tasks in a single prompt
SPLIT_PATTERN = re.compile(
    r"""
    (?:\r?\n)+\s*(?:\d+[\.\)]|[-*•])\s+   # Numbered or bulleted list items
    |;\s+                                  # Semicolons
    |\s+(?:and\s+also|and\s+then|additionally|furthermore|plus|also)\s+
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

# Secondary split for multiple sentences only when the prompt has 2+ clear asks
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.?!])\s+(?=[A-Z])")

MIN_TASK_CHARS = 12


def _clean_task(text: str) -> str:
    """Trim whitespace and strip leading list markers or filler conjunctions."""
    text = text.strip()
    text = re.sub(r"^(?:\d+[\.\)]|[-*•])\s*", "", text)
    text = re.sub(
        r"^(?:and\s+also|and\s+then|additionally|furthermore|finally|also|plus|and)\b[\s,]*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return text.strip(" ,;")

def decompose_prompt(prompt: str, max_tasks: int = 5) -> List[str]:
    """
    Split a multi-part prompt into independent sub-tasks.
    Returns [prompt] unchanged if the prompt is already a single task.
    """
    cleaned = prompt.strip()
    if not cleaned:
        return []

    # Step 1: Try explicit separators (lists, semicolons, 'and also', etc.)
    parts = [_clean_task(p) for p in SPLIT_PATTERN.split(cleaned)]
    parts = [p for p in parts if len(p) >= MIN_TASK_CHARS]

    # Step 2: If still a single block, try splitting distinct sentences
    if len(parts) <= 1:
        sentence_parts = [_clean_task(p) for p in SENTENCE_SPLIT_PATTERN.split(cleaned)]
        sentence_parts = [p for p in sentence_parts if len(p) >= MIN_TASK_CHARS]
        if len(sentence_parts) >= 2:
            parts = sentence_parts

    # Fallback: keep original prompt intact
    if len(parts) <= 1:
        return [cleaned]

    return parts[:max_tasks]


if __name__ == "__main__":
    samples = [
        "Fix the spelling in: I am lerning pyhton.",
        "Fix the spelling in: I am lerning pyhton; also design a SQL database schema for a hospital system.",
        "1. Summarize what HTTP status 200 means.\n2. Architect a multi-region distributed caching strategy with failover.",
    ]

    for i, sample in enumerate(samples, 1):
        sub_tasks = decompose_prompt(sample)
        print(f"\n--- Sample {i} ({len(sub_tasks)} task(s)) ---")
        for j, task in enumerate(sub_tasks, 1):
            print(f"  [{j}] {task}")