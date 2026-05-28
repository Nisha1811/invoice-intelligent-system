# Invoice Intelligence System

This project lets a user upload invoices and ask questions about them.

It uses:
- OCR/text extraction to read PDF and image invoices
- Chunking to split invoice text into searchable parts
- Local embeddings to convert text into vectors
- A simple JSON vector store
- RAG with Groq LLM to answer questions from invoice context

## Files

- `01_extract_text.py` - reads text from PDF/image invoices
- `02_chunk_and_embed.py` - splits text and creates embeddings
- `03_vector_store.py` - saves and searches vectors
- `04_rag_qa.py` - asks questions using RAG
- `app.py` - final combined Streamlit app
- `requirements.txt` - Python packages needed
- `.env.example` - example API key file

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Then edit `.env` and add your Groq API key:

```bash
GROQ_API_KEY=your_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

For image invoices, install Tesseract OCR on Windows and make sure it is available in PATH.

For Streamlit Cloud deployment, keep `packages.txt` in the project. It installs the system OCR package:

```bash
tesseract-ocr
```

## Run the Final App

```bash
streamlit run app.py
```

## How It Works

1. Upload invoice PDFs/images.
2. The app extracts text from the invoice.
3. Text is split into chunks.
4. Each chunk is converted into a local embedding.
5. Embeddings are stored in `data/vector_store.json`.
6. When the user asks a question, the app searches the most relevant chunks.
7. The LLM answers using only the retrieved invoice context.

## Example Questions

- What is the invoice number?
- What is the total amount?
- What GST number is mentioned?
- List all items with quantity and price.
- What is the vendor address?
- What mobile number is on the invoice?
