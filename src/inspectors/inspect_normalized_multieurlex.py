import json
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC_PATH = os.path.join(BASE_DIR, "data_processed", "MultiEURLEX", "multieurlex_train_normalized.jsonl")

with open(PROC_PATH, "r", encoding="utf-8") as f:
    first_line = f.readline()

print("First normalized JSON object:")
print(first_line)

obj = json.loads(first_line)

print("\nKeys:")
print(list(obj.keys()))

print("\nMetadata:")
print(obj.get("metadata", {}))

print("\nPreview of text:")
print(obj["text"][:500])  # show first 500 characters
