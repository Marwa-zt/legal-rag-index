import os
import json
from tqdm import tqdm


def normalize_cuad(
    input_path: str,
    output_path: str,
    split: str = "train",
):
    """
    Normalize CUAD QA-style data into a doc schema compatible with MultiEURLEX.

    Input JSONL line format (from your inspect_cuad_raw.py):
    {
      "contract_title": str,
      "context": str,
      "question": str,
      "answers": [{"text": str, "answer_start": int}, ...],
      "id": str
    }

    Output JSONL line format:
    {
      "id": str,
      "source_dataset": "CUAD",
      "source_id": str,
      "language": "en",
      "jurisdiction": "US",
      "doc_type": "contract",
      "title": str | null,
      "text": str,
      "labels": [],
      "metadata": {
          "contract_title": str,
          "question": str,
          "answers": [...],
          "split": str
      }
    }
    """
    print(f" Normalizing CUAD split '{split}'")
    print(f"   Input:  {input_path}")
    print(f"   Output: {output_path}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    n_in = 0
    n_out = 0

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for line in tqdm(fin, desc=f"Processing {split}"):
            line = line.strip()
            if not line:
                continue

            n_in += 1
            obj = json.loads(line)

            contract_title = obj.get("contract_title")
            context = obj.get("context", "")
            question = obj.get("question", "")
            answers = obj.get("answers", [])
            qa_id = obj.get("id")

            # Build normalized object
            norm = {
                "id": f"CUAD_{qa_id}",
                "source_dataset": "CUAD",
                "source_id": qa_id,
                "language": "en",
                "jurisdiction": "US",          # CUAD is mostly US contracts (SEC filings)
                "doc_type": "contract",
                "title": contract_title,
                "text": context,
                # For CUAD we don't use label indices like MultiEURLEX
                # Keep an empty list for now so schema stays consistent
                "labels": [],
                "metadata": {
                    "contract_title": contract_title,
                    "question": question,
                    "answers": answers,
                    "split": split,
                },
            }

            fout.write(json.dumps(norm, ensure_ascii=False) + "\n")
            n_out += 1

    print(f" Done split '{split}': {n_in} raw QA → {n_out} normalized docs")


if __name__ == "__main__":
    # Adjust paths to your project layout
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    RAW_PATH = os.path.join(BASE_DIR, "data_raw", "CUAD", "cuad_raw.jsonl")
    OUTPUT_PATH = os.path.join(BASE_DIR, "data_processed", "CUAD", "cuad_normalized.jsonl")

    normalize_cuad(
        input_path=RAW_PATH,
        output_path=OUTPUT_PATH,
        split="train",   # CUAD doesn't really have train/val/test splits in that file, so call it 'train'
    )
