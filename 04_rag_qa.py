"""
Step 4: Ask questions using RAG.

RAG means:
1. Retrieve the most relevant invoice chunks from the vector store.
2. Send only those chunks to the LLM.
3. Ask the LLM to answer using the invoice context.
"""

import os
import importlib.util
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def load_function(file_name: str, function_name: str):
    file_path = Path(__file__).with_name(file_name)
    module_name = file_path.stem.replace("-", "_")
    spec = importlib.util.spec_from_file_location(module_name, file_path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {file_name}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return getattr(module, function_name)


create_embeddings = load_function("02_chunk_and_embed.py", "create_embeddings")
load_vector_store = load_function("03_vector_store.py", "load_vector_store")
search_vector_store = load_function("03_vector_store.py", "search_vector_store")


SYSTEM_PROMPT = """
You are an invoice intelligence assistant.
Answer only from the provided invoice context.
If the answer is not present, say: "I could not find that in the uploaded invoice."
Be direct and include invoice name when useful.
"""


def answer_question(question: str, store_path: str = "vector_store.json") -> str:
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Set GROQ_API_KEY in a .env file before asking Groq questions.")

    records = load_vector_store(store_path)

    if not records:
        return "No invoices are indexed yet. Upload and index invoices first."

    query_embedding = create_embeddings([question])[0]
    matches = search_vector_store(records, query_embedding, top_k=5)
    context = "\n\n".join(
        f"Invoice: {record.invoice_name}, Chunk: {record.chunk_id}\n{record.text}"
        for score, record in matches
    )

    client = OpenAI(base_url=GROQ_BASE_URL, api_key=os.getenv("GROQ_API_KEY"))
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Invoice context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0,
    )

    return response.choices[0].message.content or ""


if __name__ == "__main__":
    user_question = input("Ask a question about your invoices: ")
    print(answer_question(user_question))
