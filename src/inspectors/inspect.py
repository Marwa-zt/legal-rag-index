import json
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
RAW_PATH = os.path.join(BASE_DIR, "data_raw", "MultiEURLEX", "multieurlex_train.jsonl")

# open first line to inspect structure
with open(RAW_PATH, "r", encoding="utf-8") as f:
    first_line = f.readline()

print("First JSON object:")
print(first_line)

obj = json.loads(first_line)
print("\nKeys in JSON object:")
print(obj.keys())
