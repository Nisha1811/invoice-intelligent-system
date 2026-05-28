"""
Step 3: Store embeddings and search the most relevant chunks.

This is a simple JSON vector store. It is easy to understand and good for a
beginner project. Later you can replace it with FAISS, Chroma, Pinecone, etc.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class VectorRecord:
    invoice_name: str
    chunk_id: int
    text: str
    embedding: list[float]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


def save_vector_store(records: list[VectorRecord], path: str | Path = "vector_store.json") -> None:
    store_path = Path(path)
    store_path.write_text(json.dumps([asdict(record) for record in records], indent=2), encoding="utf-8")


def load_vector_store(path: str | Path = "vector_store.json") -> list[VectorRecord]:
    store_path = Path(path)

    if not store_path.exists():
        return []

    data = json.loads(store_path.read_text(encoding="utf-8"))
    return [VectorRecord(**item) for item in data]


def search_vector_store(
    records: list[VectorRecord],
    query_embedding: list[float],
    top_k: int = 5,
) -> list[tuple[float, VectorRecord]]:
    scored = [
        (cosine_similarity(query_embedding, record.embedding), record)
        for record in records
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]


if __name__ == "__main__":
    print("This file contains reusable vector store functions.")
