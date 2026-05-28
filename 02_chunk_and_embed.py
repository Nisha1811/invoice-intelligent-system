"""
Step 2: Split invoice text into chunks and create local embeddings.

Embeddings convert text into numbers so similar text can be searched later.
This beginner version uses a small local hashing embedding, so it does not
need an OpenAI API key.
"""

import hashlib
import math
import re
from dataclasses import dataclass


@dataclass
class Chunk:
    invoice_name: str
    chunk_id: int
    text: str
    embedding: list[float] | None = None


def chunk_text(invoice_name: str, text: str, chunk_size: int = 900, overlap: int = 150) -> list[Chunk]:
    clean_text = " ".join(text.split())
    chunks: list[Chunk] = []
    start = 0
    chunk_id = 1

    while start < len(clean_text):
        end = start + chunk_size
        chunk = clean_text[start:end].strip()

        if chunk:
            chunks.append(Chunk(invoice_name=invoice_name, chunk_id=chunk_id, text=chunk))
            chunk_id += 1

        start = max(end - overlap, end)

    return chunks


def create_local_embedding(text: str, dimensions: int = 384) -> list[float]:
    vector = [0.0] * dimensions
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())

    for word in words:
        digest = hashlib.md5(word.encode("utf-8")).hexdigest()
        index = int(digest[:8], 16) % dimensions
        vector[index] += 1.0

    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def create_embeddings(texts: list[str]) -> list[list[float]]:
    return [create_local_embedding(text) for text in texts]


if __name__ == "__main__":
    sample_text = "Invoice No: INV-101 Total: 5600 GST: 18 percent Vendor: ABC Traders"
    chunks = chunk_text("sample_invoice.pdf", sample_text)
    embeddings = create_embeddings([chunk.text for chunk in chunks])

    for chunk, embedding in zip(chunks, embeddings):
        chunk.embedding = embedding
        print(chunk.invoice_name, chunk.chunk_id, len(chunk.embedding))
