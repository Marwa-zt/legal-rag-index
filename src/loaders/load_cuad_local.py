import json
import os
from tqdm import tqdm

def load_cuad_local(input_path, output_path):
    """
    Loads CUAD_squad.json locally (SQuAD-style format)
    and converts it to JSONL for processing.
    """
    print(" Loading local CUAD SQuAD-style dataset...")
    print(f" Input file: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)["data"]   # CUAD is in SQuAD format

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f" Saving normalized JSONL → {output_path}")
    count = 0

    with open(output_path, "w", encoding="utf-8") as out:
        for contract in tqdm(data, desc="Processing contracts"):
            title = contract.get("title", "")

            for paragraph in contract["paragraphs"]:
                context = paragraph["context"]

                for qa in paragraph["qas"]:
                    qa_obj = {
                        "contract_title": title,
                        "context": context,
                        "question": qa["question"],
                        "answers": qa.get("answers", []),
                        "id": qa["id"],
                    }
                    out.write(json.dumps(qa_obj, ensure_ascii=False) + "\n")
                    count += 1

    print(f" Done! Saved {count} CUAD QA examples.")


if __name__ == "__main__":
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    RAW_PATH = os.path.join(BASE_DIR, "data_raw", "CUAD", "CUAD_squad.json")
    OUTPUT_PATH = os.path.join(BASE_DIR, "data_raw", "CUAD", "cuad_raw.jsonl")

    load_cuad_local(RAW_PATH, OUTPUT_PATH)
