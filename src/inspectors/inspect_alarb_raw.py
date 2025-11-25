import json
import itertools
from pathlib import Path

RAW_DIR = Path("data_raw/ALARB")

FILES = [
    RAW_DIR / "ALARB_train.jsonl",
    RAW_DIR / "alarb_test.jsonl",
]

def inspect_file(path):
    print(f"\n=== Inspecting {path.name} ===")
    if not path.exists():
        print(f"[ERROR] File not found: {path}")
        return

    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(itertools.islice(f, 2), 1):
            obj = json.loads(line)
            print(f"\n--- Object {i} ---")
            print(json.dumps(obj, indent=2, ensure_ascii=False))
            print("Keys:", obj.keys())
            print("=" * 40)

def main():
    for f in FILES:
        inspect_file(f)

if __name__ == "__main__":
    main()
