import os
import json

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PATH = os.path.join(BASE_DIR, "data_processed", "CUAD", "cuad_normalized.jsonl")

print(" Showing the first 3 normalized CUAD objects:\n")

with open(PATH, "r", encoding="utf-8") as f:
    for i in range(3):
        line = f.readline()
        if not line:
            break

        obj = json.loads(line)
        print(f"------ Object {i+1} ------")
        print(json.dumps(obj, indent=2, ensure_ascii=False))
        print("\nText preview:")
        print(obj["text"][:300], "...\n")  # preview first 300 chars
        print("\n===========================\n")
