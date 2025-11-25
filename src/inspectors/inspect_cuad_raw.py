import os, json

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PATH = os.path.join(BASE_DIR, "data_raw", "CUAD", "cuad_raw.jsonl")

with open(PATH, "r", encoding="utf-8") as f:
    line = f.readline()

print("First CUAD object:")
print(line)
print("\nKeys:", json.loads(line).keys())
