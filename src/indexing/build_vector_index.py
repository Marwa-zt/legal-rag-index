import json
from pathlib import Path
from typing import List, Dict, Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
CHUNKS_PATH = ROOT_DIR / "data_index" / "legal_chunks.jsonl"
INDEX_DIR = ROOT_DIR / "data_index" / "faiss_index"
INDEX_PATH = INDEX_DIR / "legal_faiss.index"
META_PATH = INDEX_DIR / "legal_chunks_meta.jsonl"

# E5-style model (good multilingual, incl. Arabic)
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-base"

BATCH_SIZE = 64


def load_chunks(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def main():
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Chunks file not found: {CHUNKS_PATH}")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    # We'll build an IndexFlatIP (inner product) with normalized vectors = cosine similarity
    index = None
    all_meta_out = META_PATH.open("w", encoding="utf-8")

    texts_batch: List[str] = []
    meta_batch: List[Dict[str, Any]] = []
    total = 0

    print(f"Building index from: {CHUNKS_PATH}")
    for obj in tqdm(load_chunks(CHUNKS_PATH), desc="Indexing chunks"):

        chunk_text = obj["text"]
        # E5 expects "passage: " prefix for docs
        # see E5 docs, but this simple prefix is usually enough
        texts_batch.append(f"passage: {chunk_text}")
        meta_batch.append({
            "id": obj["id"],
            "source_doc_id": obj.get("source_doc_id"),
            "source_dataset": obj.get("source_dataset"),
            "source_id": obj.get("source_id"),
            "language": obj.get("language"),
            "jurisdiction": obj.get("jurisdiction"),
            "doc_type": obj.get("doc_type"),
            "title": obj.get("title"),
            "chunk_index": obj.get("chunk_index"),
            "metadata": obj.get("metadata", {}),
            "text": chunk_text,  # we keep full chunk text here
        })

        if len(texts_batch) >= BATCH_SIZE:
            embeddings = model.encode(
                texts_batch,
                batch_size=BATCH_SIZE,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            if index is None:
                dim = embeddings.shape[1]
                index = faiss.IndexFlatIP(dim)

            index.add(embeddings.astype("float32"))

            # write meta
            for meta_obj in meta_batch:
                all_meta_out.write(json.dumps(meta_obj, ensure_ascii=False) + "\n")

            total += len(texts_batch)
            texts_batch = []
            meta_batch = []

    # Remaining
    if texts_batch:
        embeddings = model.encode(
            texts_batch,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        if index is None:
            dim = embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)

        index.add(embeddings.astype("float32"))

        for meta_obj in meta_batch:
            all_meta_out.write(json.dumps(meta_obj, ensure_ascii=False) + "\n")
        total += len(texts_batch)

    all_meta_out.close()

    faiss.write_index(index, str(INDEX_PATH))

    print(" Finished building index.")
    print(f"  Total vectors: {total}")
    print(f"  Index saved to: {INDEX_PATH}")
    print(f"  Metadata saved to: {META_PATH}")


if __name__ == "__main__":
    main()
