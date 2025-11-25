import json
import os
from pathlib import Path
from typing import Dict, Any, List

# Paths (adjust if needed)
ROOT_DIR = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT_DIR / "data_processed" / "legal_corpus.jsonl"
OUTPUT_DIR = ROOT_DIR / "data_index"
OUTPUT_PATH = OUTPUT_DIR / "legal_chunks.jsonl"

# Chunking params
MAX_CHARS = 1500      # approx ~500-700 tokens
OVERLAP_CHARS = 200   # to keep context continuity


def chunk_text(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP_CHARS) -> List[str]:
    """
    Simple character-based chunking with overlap.
    Keeps strong paragraphs when possible (split on double newlines).
    """
    text = text.strip()
    if not text:
        return []

    # Prefer splitting by paragraphs
    paragraphs = text.split("\n\n")

    chunks = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # If a single paragraph is too long, hard split it
        if len(para) > max_chars:
            start = 0
            while start < len(para):
                end = min(start + max_chars, len(para))
                part = para[start:end].strip()
                if part:
                    chunks.append(part)
                start = end - overlap if end - overlap > start else end
            continue

        # Try to append to current chunk
        if len(current) + len(para) + 2 <= max_chars:
            if current:
                current += "\n\n" + para
            else:
                current = para
        else:
            # Finish current chunk
            if current:
                chunks.append(current)
            current = para

    if current:
        chunks.append(current)

    # Second pass to add overlap between chunks
    if len(chunks) <= 1:
        return chunks

    overlapped_chunks = []
    for i, ch in enumerate(chunks):
        if i == 0:
            overlapped_chunks.append(ch)
            continue

        # Take a tail from previous chunk as overlap
        prev = chunks[i - 1]
        overlap_tail = prev[-overlap:]
        merged = overlap_tail + "\n\n" + ch
        overlapped_chunks.append(merged)

    return overlapped_chunks


def build_chunks():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_docs = 0
    total_chunks = 0

    with INPUT_PATH.open("r", encoding="utf-8") as fin, \
         OUTPUT_PATH.open("w", encoding="utf-8") as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue

            obj: Dict[str, Any] = json.loads(line)
            total_docs += 1

            doc_id = obj.get("id")
            text = obj.get("text", "") or ""
            source_dataset = obj.get("source_dataset")
            language = obj.get("language")
            jurisdiction = obj.get("jurisdiction")
            doc_type = obj.get("doc_type")
            title = obj.get("title")
            metadata = obj.get("metadata", {})

            chunks = chunk_text(text)
            if not chunks:
                continue

            for idx, chunk_text_str in enumerate(chunks):
                chunk = {
                    "id": f"{doc_id}__chunk_{idx}",
                    "source_doc_id": doc_id,
                    "source_dataset": source_dataset,
                    "source_id": obj.get("source_id"),
                    "language": language,
                    "jurisdiction": jurisdiction,
                    "doc_type": doc_type,
                    "title": title,
                    "chunk_index": idx,
                    "text": chunk_text_str,
                    "metadata": metadata,
                }
                fout.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                total_chunks += 1

    print(f"Finished chunking.")
    print(f"  Input docs: {total_docs}")
    print(f"  Output chunks: {total_chunks}")
    print(f"  Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Unified corpus not found: {INPUT_PATH}")
    build_chunks()
