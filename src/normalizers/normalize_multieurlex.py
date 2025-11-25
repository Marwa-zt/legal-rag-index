import os
import json
from tqdm import tqdm

# --------- CONFIG ---------
TARGET_LANGUAGES = ["en", "fr"]  
SOURCE_DATASET_NAME = "MultiEURLEX"
JURISDICTION = "EU"
DOC_TYPE = "statute"
# --------------------------


def normalize_split(input_path, output_path, split_name):
    """
    Read a raw MultiEURLEX JSONL file and write a normalized JSONL file.
    One row per (document, language) for languages in TARGET_LANGUAGES.
    """
    print(f" Normalizing split '{split_name}'")
    print(f"   Input:  {input_path}")
    print(f"   Output: {output_path}")

    total_in = 0
    total_out = 0

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for line in tqdm(fin, desc=f"Processing {split_name}"):
            total_in += 1
            if not line.strip():
                continue

            obj = json.loads(line)

            celex_id = obj.get("celex_id")
            texts = obj.get("text", {})
            labels = obj.get("labels", [])

            # For each target language, create one normalized document if text exists
            for lang in TARGET_LANGUAGES:
                lang_text = texts.get(lang)
                if not lang_text:
                    continue  # no text in this language for this doc

                norm_doc = {
                    "id": f"{SOURCE_DATASET_NAME}_{celex_id}_{lang}",
                    "source_dataset": SOURCE_DATASET_NAME,
                    "source_id": celex_id,
                    "language": lang,
                    "jurisdiction": JURISDICTION,
                    "doc_type": DOC_TYPE,
                    # we could try to extract a title later; for now keep null
                    "title": None,
                    "text": lang_text,
                    "labels": labels,
                    "metadata": {
                        "celex_id": celex_id,
                        "split": split_name
                    }
                }

                fout.write(json.dumps(norm_doc, ensure_ascii=False) + "\n")
                total_out += 1

    print(f" Done split '{split_name}': {total_in} raw docs → {total_out} normalized docs\n")


if __name__ == "__main__":
    # Base project dir = two levels up from this file
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    RAW_DIR = os.path.join(BASE_DIR, "data_raw", "MultiEURLEX")
    PROC_DIR = os.path.join(BASE_DIR, "data_processed", "MultiEURLEX")
    os.makedirs(PROC_DIR, exist_ok=True)

    splits = ["train", "validation", "test"]

    for split in splits:
        input_path = os.path.join(RAW_DIR, f"multieurlex_{split}.jsonl")
        output_path = os.path.join(PROC_DIR, f"multieurlex_{split}_normalized.jsonl")

        if not os.path.exists(input_path):
            print(f" Raw file not found for split '{split}', skipping: {input_path}")
            continue

        normalize_split(input_path, output_path, split)
