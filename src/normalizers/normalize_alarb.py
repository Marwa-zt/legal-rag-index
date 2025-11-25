# src/normalizers/normalize_alarb.py

import json
from pathlib import Path

from tqdm import tqdm


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(objs, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for obj in objs:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def build_text(raw_obj: dict) -> str:
    """
    Build a single textual field from the structured ALARB fields.
    We keep clear section headers to make RAG retrieval easier later.
    """
    case_facts = raw_obj.get("case_facts") or []
    court_reasoning = raw_obj.get("court_reasoning") or []
    applicable_laws = raw_obj.get("applicable_laws") or []
    verdict = raw_obj.get("verdict") or ""

    parts = []

    if case_facts:
        parts.append("الوقائع:\n" + "\n".join(case_facts))

    if court_reasoning:
        parts.append("التعليل:\n" + "\n".join(court_reasoning))

    if verdict:
        parts.append("الحكم:\n" + verdict)

    if applicable_laws:
        parts.append("النصوص النظامية:\n" + "\n".join(applicable_laws))

    return "\n\n".join(parts).strip()


def normalize_obj(raw_obj: dict, idx: int, split: str) -> dict:
    """
    Convert one ALARB raw object into the unified corpus schema:

    {
      "id": str,
      "source_dataset": "ALARB",
      "source_id": str,
      "language": "ar",
      "jurisdiction": "SA",
      "doc_type": "case_law",
      "title": null | str,
      "text": str,
      "labels": [],
      "metadata": { ... }
    }
    """
    text = build_text(raw_obj)

    norm_id = f"ALARB_{split}_{idx}"

    norm_obj = {
        "id": norm_id,
        "source_dataset": "ALARB",
        "source_id": norm_id,
        "language": "ar",
        # ALARB is Saudi commercial court decisions
        "jurisdiction": "SA",
        "doc_type": "case_law",
        # No explicit title field in ALARB; you can later derive one if needed
        "title": None,
        "text": text,
        # No classification labels for ALARB (this is mainly for RAG)
        "labels": [],
        "metadata": {
            "split": split,
            # Keep structured fields in metadata for future use
            "case_facts": raw_obj.get("case_facts"),
            "court_reasoning": raw_obj.get("court_reasoning"),
            "applicable_laws": raw_obj.get("applicable_laws"),
            "verdict": raw_obj.get("verdict"),
        },
    }

    return norm_obj


def normalize_split(split: str, in_path: Path, out_path: Path):
    print(f"\n Normalizing split '{split}'")
    print(f"   Input:  {in_path}")
    print(f"   Output: {out_path}")

    raw_docs = list(read_jsonl(in_path))

    norm_docs = []
    for i, obj in enumerate(tqdm(raw_docs, desc=f"Processing {split}")):
        norm_docs.append(normalize_obj(obj, i, split))

    write_jsonl(norm_docs, out_path)

    print(
        f" Done split '{split}': "
        f"{len(raw_docs)} raw docs → {len(norm_docs)} normalized docs"
    )


def main():
    # Project root: legal-rag/
    base_dir = Path(__file__).resolve().parents[2]

    raw_dir = base_dir / "data_raw" / "ALARB"
    out_dir = base_dir / "data_processed" / "ALARB"

    # Be careful with the exact filenames (case-sensitive on some systems)
    splits = {
        "train": "ALARB_train.jsonl",
        "test": "alarb_test.jsonl",
    }

    for split, filename in splits.items():
        in_path = raw_dir / filename
        out_path = out_dir / f"alarb_{split}_normalized.jsonl"
        normalize_split(split, in_path, out_path)


if __name__ == "__main__":
    main()
