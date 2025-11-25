import json
from pathlib import Path
from tqdm import tqdm


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, objs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for obj in objs:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def build_corpus():
    base_dir = Path(__file__).resolve().parents[2]
    print(f"Project root: {base_dir}")

    # Where normalized data lives
    processed = base_dir / "data_processed"

    # Output file
    out_corpus = processed / "legal_corpus.jsonl"
    out_stats = processed / "legal_corpus_stats.json"

    normalized_files = [
        processed / "ALARB" / "alarb_train_normalized.jsonl",
        processed / "ALARB" / "alarb_test_normalized.jsonl",

        processed / "CUAD" / "cuad_normalized.jsonl",

        processed / "MultiEURLEX" / "multieurlex_train_normalized.jsonl",
        processed / "MultiEURLEX" / "multieurlex_test_normalized.jsonl",
        processed / "MultiEURLEX" / "multieurlex_validation_normalized.jsonl",
    ]

    all_docs = []
    stats = {"datasets": {}, "total_docs": 0}

    for file_path in normalized_files:
        if not file_path.exists():
            print(f" Missing file: {file_path}")
            continue

        print(f" Loading {file_path.name} ...")

        count = 0
        for obj in tqdm(read_jsonl(file_path)):
            all_docs.append(obj)
            count += 1

        dataset_name = obj.get("source_dataset", "Unknown")
        stats["datasets"][dataset_name] = stats["datasets"].get(dataset_name, 0) + count

    stats["total_docs"] = len(all_docs)

    # Write output corpus
    print(f"\n Saving unified corpus → {out_corpus}")
    write_jsonl(out_corpus, all_docs)

    # Write stats
    print(f" Saving statistics → {out_stats}")
    with out_stats.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n Unified legal corpus created successfully!")
    print(f"Total documents: {stats['total_docs']}")


if __name__ == "__main__":
    build_corpus()
