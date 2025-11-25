from datasets import load_dataset
import os
import json
from tqdm import tqdm

def load_and_save_multieurlex(raw_dir):
    """
    Loads MultiEURLEX from HuggingFace and saves each split to JSONL in data_raw.
    """

    print(" Loading MultiEURLEX from HuggingFace...")
    dataset = load_dataset("multi_eurlex", "all_languages")


    os.makedirs(raw_dir, exist_ok=True)

    for split_name, split in dataset.items():
        output_path = os.path.join(raw_dir, f"multieurlex_{split_name}.jsonl")

        print(f"💾 Saving {split_name} → {output_path}")

        with open(output_path, "w", encoding="utf-8") as f:
            for row in tqdm(split):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(" MultiEURLEX saved successfully!")


if __name__ == "__main__":
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
    RAW_DIR = os.path.join(BASE_DIR, "data_raw", "MultiEURLEX")

    load_and_save_multieurlex(RAW_DIR)
