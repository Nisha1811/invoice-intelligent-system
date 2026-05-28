"""
Final combined Invoice Intelligence System.

Run:
    streamlit run app.py

Features:
- Upload PDF/image invoices
- Extract text using PDF text extraction or OCR
- Split invoice text into chunks
- Create embeddings
- Store vectors in a simple JSON vector store
- Ask natural-language questions using RAG + LLM
"""

import hashlib
import html
import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import streamlit as st
from dotenv import load_dotenv
from openai import AuthenticationError, OpenAI
from PIL import Image
from pypdf import PdfReader
import pytesseract
from pytesseract import TesseractNotFoundError


load_dotenv()

DATA_DIR = Path("data")
INVOICE_DIR = DATA_DIR / "invoices"
STORE_PATH = DATA_DIR / "vector_store.json"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
CHAT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

SUPPORTED_PDF = {".pdf"}
SUPPORTED_IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
WINDOWS_TESSERACT_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
LINUX_TESSERACT_PATH = Path("/usr/bin/tesseract")
EXAMPLE_QUESTIONS = [
    "What is the total amount?",
    "What is the invoice number?",
    "List all items with quantity and price.",
    "What is the GST or tax amount?",
    "What is the mobile number?",
    "What is the billing address?",
]

if WINDOWS_TESSERACT_PATH.exists():
    pytesseract.pytesseract.tesseract_cmd = str(WINDOWS_TESSERACT_PATH)
elif LINUX_TESSERACT_PATH.exists():
    pytesseract.pytesseract.tesseract_cmd = str(LINUX_TESSERACT_PATH)


@dataclass
class VectorRecord:
    invoice_name: str
    chunk_id: int
    text: str
    embedding: list[float]


def apply_custom_styles(theme: str) -> None:
    is_dark = theme == "Dark"
    values = {
        "__APP_BG__": "#0f172a" if is_dark else "#f5f7fb",
        "__PANEL__": "#111827" if is_dark else "#ffffff",
        "__SIDEBAR__": "#020617" if is_dark else "#ffffff",
        "__SIDEBAR_INK__": "#e5e7eb" if is_dark else "#182033",
        "__INK__": "#e5e7eb" if is_dark else "#182033",
        "__MUTED__": "#9ca3af" if is_dark else "#667085",
        "__LINE__": "#334155" if is_dark else "#d9e0ea",
        "__INPUT_BG__": "#1f2937" if is_dark else "#f8fafc",
        "__HERO_START__": "#111827" if is_dark else "#ffffff",
        "__HERO_MID__": "#1f2937" if is_dark else "#f8fafc",
        "__HERO_END__": "#334155" if is_dark else "#eef4ff",
        "__HERO_TEXT__": "#ffffff" if is_dark else "#182033",
        "__HERO_SUBTEXT__": "#d0d5dd" if is_dark else "#475467",
        "__HERO_BORDER__": "rgba(255, 255, 255, 0.08)" if is_dark else "#d9e0ea",
        "__HERO_PAD__": "1.45rem 1.65rem" if is_dark else "1.25rem 1.45rem",
        "__HERO_TITLE__": "2.15rem" if is_dark else "1.95rem",
        "__PLACEHOLDER__": "#cbd5e1" if is_dark else "#667085",
        "__BUTTON_TEXT__": "#ffffff" if is_dark else "#ffffff",
        "__SIDEBAR_CARD__": "#111827" if is_dark else "#f8fafc",
        "__SIDEBAR_CARD_LINE__": "#334155" if is_dark else "#e5e7eb",
        "__SIDEBAR_STAT_MUTED__": "#9ca3af" if is_dark else "#667085",
        "__SIDEBAR_STAT_INK__": "#f9fafb" if is_dark else "#182033",
        "__PILL_BG__": "#1f2937" if is_dark else "#eef2f6",
        "__PILL_INK__": "#e5e7eb" if is_dark else "#344054",
    }

    css = """
        <style>
        :root {
            --app-bg: __APP_BG__;
            --panel: __PANEL__;
            --sidebar: __SIDEBAR__;
            --sidebar-ink: __SIDEBAR_INK__;
            --ink: __INK__;
            --muted: __MUTED__;
            --line: __LINE__;
            --input-bg: __INPUT_BG__;
            --hero-start: __HERO_START__;
            --hero-mid: __HERO_MID__;
            --hero-end: __HERO_END__;
            --accent: #f04438;
            --accent-dark: #d92d20;
        }

        .stApp {
            background: var(--app-bg);
            color: var(--ink);
        }

        .block-container {
            max-width: 1180px;
            padding-top: 1.15rem;
            padding-bottom: 3rem;
        }

        [data-testid="stSidebar"] {
            background: var(--sidebar);
        }

        [data-testid="stHeader"] {
            background: var(--app-bg);
            border-bottom: 1px solid var(--line);
        }

        [data-testid="stDecoration"] {
            background: transparent;
        }

        [data-testid="stSidebar"] * {
            color: var(--sidebar-ink);
        }

        [data-testid="stSidebar"] div[data-testid="stRadio"] label {
            color: var(--sidebar-ink);
        }

        div[data-testid="stMetric"] {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 0.9rem 1rem;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
        }

        .hero {
            background: linear-gradient(135deg, var(--hero-start) 0%, var(--hero-mid) 56%, var(--hero-end) 100%);
            color: __HERO_TEXT__;
            border-radius: 8px;
            padding: __HERO_PAD__;
            margin-bottom: 1.2rem;
            border: 1px solid __HERO_BORDER__;
            border-left: 4px solid var(--accent);
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
        }

        .hero h1 {
            margin: 0 0 0.45rem 0;
            font-size: __HERO_TITLE__;
            line-height: 1.1;
            letter-spacing: 0;
        }

        .hero p {
            margin: 0;
            color: __HERO_SUBTEXT__;
            max-width: 760px;
            font-size: 1rem;
        }

        .status-row {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.8rem;
            margin: 0 0 1.2rem 0;
        }

        .status-card {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
        }

        .sidebar-stat {
            background: __SIDEBAR_CARD__;
            border: 1px solid __SIDEBAR_CARD_LINE__;
            border-radius: 8px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.75rem;
        }

        .sidebar-stat span {
            display: block;
            color: __SIDEBAR_STAT_MUTED__ !important;
            font-size: 0.78rem;
            margin-bottom: 0.3rem;
        }

        .sidebar-stat strong {
            color: __SIDEBAR_STAT_INK__ !important;
            font-size: 1.15rem;
        }

        .status-card span {
            display: block;
            color: var(--muted);
            font-size: 0.82rem;
            margin-bottom: 0.35rem;
        }

        .status-card strong {
            color: var(--ink);
            font-size: 1.25rem;
        }

        .panel {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1.2rem;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
            margin-bottom: 1rem;
        }

        .panel-title {
            font-size: 1.15rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
            color: var(--ink);
        }

        .panel-help {
            color: var(--muted);
            font-size: 0.92rem;
            margin-bottom: 1rem;
        }

        .answer-box {
            background: var(--panel);
            border-left: 4px solid var(--accent);
            border-radius: 8px;
            padding: 1rem 1.1rem;
            border-top: 1px solid var(--line);
            border-right: 1px solid var(--line);
            border-bottom: 1px solid var(--line);
            margin-top: 1rem;
        }

        .answer-box p, .answer-box li, .answer-box div, .answer-box ol, .answer-box ul {
            color: var(--ink) !important;
            font-size: 0.98rem;
            line-height: 1.65;
        }

        .answer-box ol, .answer-box ul {
            margin-top: 0.4rem;
            padding-left: 1.25rem;
        }

        .answer-box li {
            margin-bottom: 0.35rem;
        }

        .answer-label {
            color: var(--muted);
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
        }

        .file-pill {
            display: inline-block;
            background: __PILL_BG__;
            color: __PILL_INK__;
            border-radius: 999px;
            padding: 0.28rem 0.65rem;
            margin: 0.16rem 0.2rem 0.16rem 0;
            font-size: 0.84rem;
            border: 1px solid var(--line);
        }

        .stButton > button {
            border-radius: 8px;
            border: 1px solid var(--accent);
            background: var(--accent);
            color: __BUTTON_TEXT__ !important;
            font-weight: 700;
            min-height: 2.55rem;
        }

        .stButton > button:hover {
            border-color: var(--accent-dark);
            background: var(--accent-dark);
            color: __BUTTON_TEXT__ !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            border-bottom: 1px solid var(--line);
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 0.7rem 0.9rem;
            font-weight: 700;
        }

        div[data-testid="stFileUploader"] section {
            border-radius: 8px;
            border: 1px dashed #98a2b3;
            background: var(--input-bg);
        }

        div[data-testid="stFileUploader"] section * {
            color: var(--ink) !important;
        }

        div[data-testid="stFileUploader"] small {
            color: var(--muted) !important;
        }

        div[data-testid="stFileUploader"] button {
            background: var(--panel);
            color: var(--ink) !important;
            border: 1px solid var(--line);
        }

        div[data-testid="stFileUploaderFile"] {
            color: var(--ink) !important;
        }

        div[data-testid="stFileUploaderFile"] * {
            color: var(--ink) !important;
        }

        div[data-testid="stExpander"] {
            border-radius: 8px;
            border-color: var(--line);
            background: var(--panel);
        }

        .stTextInput input, .stTextArea textarea {
            background: var(--input-bg);
            color: var(--ink) !important;
            border-color: var(--line);
        }

        .stTextInput input::placeholder, .stTextArea textarea::placeholder {
            color: __PLACEHOLDER__ !important;
            opacity: 1 !important;
        }

        div[data-baseweb="input"] {
            background: var(--input-bg);
            border-color: var(--line);
        }

        div[data-baseweb="input"] input {
            color: var(--ink) !important;
            -webkit-text-fill-color: var(--ink) !important;
        }

        div[data-baseweb="input"] input::placeholder {
            color: __PLACEHOLDER__ !important;
            -webkit-text-fill-color: __PLACEHOLDER__ !important;
            opacity: 1 !important;
        }

        p, label, .stMarkdown, .stCaption, [data-testid="stMarkdownContainer"] {
            color: var(--ink);
        }

        @media (max-width: 760px) {
            .status-row {
                grid-template-columns: 1fr;
            }

            .hero h1 {
                font-size: 1.8rem;
            }
        }
        </style>
    """

    for placeholder, value in values.items():
        css = css.replace(placeholder, value)

    st.markdown(css, unsafe_allow_html=True)


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>Invoice Intelligence System</h1>
            <p>Upload invoice PDFs or images, extract the text with OCR, and ask direct questions about bill numbers, totals, GST, addresses, items, and contacts.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_cards(records: list[VectorRecord]) -> None:
    invoice_count = len({record.invoice_name for record in records})
    chunk_count = len(records)
    key_status = "Connected" if has_groq_key() else "Search only"
    ocr_status = "Ready" if WINDOWS_TESSERACT_PATH.exists() else "Check PATH"

    st.markdown(
        f"""
        <div class="status-row">
            <div class="status-card"><span>Indexed invoices</span><strong>{invoice_count}</strong></div>
            <div class="status-card"><span>Search chunks</span><strong>{chunk_count}</strong></div>
            <div class="status-card"><span>Groq / OCR</span><strong>{key_status} / {ocr_status}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(records: list[VectorRecord]) -> str:
    invoice_names = sorted({record.invoice_name for record in records})

    with st.sidebar:
        st.markdown("## Invoice AI")
        st.caption("RAG invoice question answering")
        theme = st.radio("Theme", ["Light", "Dark"], horizontal=True, key="theme_choice")
        st.divider()
        st.markdown(
            f"""
            <div class="sidebar-stat"><span>Invoices</span><strong>{len(invoice_names)}</strong></div>
            <div class="sidebar-stat"><span>Chunks</span><strong>{len(records)}</strong></div>
            <div class="sidebar-stat"><span>Groq</span><strong>{"Ready" if has_groq_key() else "Missing key"}</strong></div>
            <div class="sidebar-stat"><span>OCR</span><strong>{"Ready" if WINDOWS_TESSERACT_PATH.exists() else "Needs setup"}</strong></div>
            """,
            unsafe_allow_html=True,
        )

        if invoice_names:
            st.divider()
            st.markdown("### Files")
            for invoice_name in invoice_names[:10]:
                st.caption(invoice_name)

            if len(invoice_names) > 10:
                st.caption(f"+ {len(invoice_names) - 10} more")

    return theme


def ensure_folders() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    INVOICE_DIR.mkdir(exist_ok=True)


def extract_text_from_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append(f"\n--- Page {page_number} ---\n{text}")

    return "\n".join(pages).strip()


def extract_text_from_image(path: Path) -> str:
    image = Image.open(path)

    try:
        return pytesseract.image_to_string(image).strip()
    except TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract OCR is not installed or it is not added to PATH. "
            "Install Tesseract OCR to read JPG/PNG invoice images, or upload a text-based PDF."
        ) from exc


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()

    if suffix in SUPPORTED_PDF:
        return extract_text_from_pdf(path)

    if suffix in SUPPORTED_IMAGE:
        return extract_text_from_image(path)

    raise ValueError(f"Unsupported invoice type: {path.suffix}")


def chunk_text(invoice_name: str, text: str, chunk_size: int = 900, overlap: int = 150) -> list[dict]:
    clean_text = " ".join(text.split())
    chunks = []
    start = 0
    chunk_id = 1

    while start < len(clean_text):
        end = start + chunk_size
        chunk = clean_text[start:end].strip()

        if chunk:
            chunks.append({"invoice_name": invoice_name, "chunk_id": chunk_id, "text": chunk})
            chunk_id += 1

        start = max(end - overlap, end)

    return chunks


def has_groq_key() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


def create_local_embedding(text: str, dimensions: int = 384) -> list[float]:
    """Small fallback embedding so the demo works without an API key."""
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


def load_vector_store() -> list[VectorRecord]:
    if not STORE_PATH.exists():
        return []

    data = json.loads(STORE_PATH.read_text(encoding="utf-8"))
    return [VectorRecord(**item) for item in data]


def save_vector_store(records: list[VectorRecord]) -> None:
    STORE_PATH.write_text(json.dumps([asdict(record) for record in records], indent=2), encoding="utf-8")


def cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float:
    a_values = list(a)
    b_values = list(b)
    dot = sum(x * y for x, y in zip(a_values, b_values))
    norm_a = math.sqrt(sum(x * x for x in a_values))
    norm_b = math.sqrt(sum(y * y for y in b_values))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


def search_records(records: list[VectorRecord], question: str, top_k: int = 5) -> list[tuple[float, VectorRecord]]:
    query_embedding = create_embeddings([question])[0]
    scored = [(cosine_similarity(query_embedding, record.embedding), record) for record in records]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]


def build_context(matches: list[tuple[float, VectorRecord]]) -> str:
    return "\n\n".join(
        f"Invoice: {record.invoice_name}, Chunk: {record.chunk_id}, Score: {score:.3f}\n{record.text}"
        for score, record in matches
    )


def is_phone_question(question: str) -> bool:
    question_lower = question.lower()
    return any(word in question_lower for word in ["mobile", "phone", "contact", "telephone"])


def extract_possible_phone_numbers(records: list[VectorRecord]) -> list[str]:
    results = []
    seen = set()

    for record in records:
        for match in re.finditer(r"(?<!\d)(?:\+?\d[\d\s().-]{8,}\d)(?!\d)", record.text):
            raw_number = match.group(0).strip()
            digits_only = re.sub(r"\D", "", raw_number)

            if not 10 <= len(digits_only) <= 13:
                continue

            start = max(match.start() - 45, 0)
            end = min(match.end() + 45, len(record.text))
            nearby_text = record.text[start:end].strip()
            key = (record.invoice_name, digits_only)

            if key not in seen:
                seen.add(key)
                results.append(
                    f"{digits_only} from {record.invoice_name} near text: \"{nearby_text}\""
                )

    return results


def clean_answer_for_display(answer: str) -> str:
    cleaned = answer.strip()
    cleaned = re.sub(r"\s+(\d+\.\s+)", r"\n\1", cleaned)
    cleaned = re.sub(r"^\s+", "", cleaned)
    return cleaned


def answer_with_llm(question: str, context: str) -> str:
    if not has_groq_key():
        return (
            "GROQ_API_KEY is not set, so I used search only.\n\n"
            f"Most relevant invoice text:\n{context[:1800]}"
        )

    client = OpenAI(base_url=GROQ_BASE_URL, api_key=os.getenv("GROQ_API_KEY"))

    try:
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an invoice intelligence assistant. "
                        "Answer only from the invoice context. "
                        "If the answer is missing, say you could not find it. "
                        "If the user asks for a phone or mobile number and only unlabeled "
                        "phone-like numbers are present, list them as possible phone numbers. "
                        "For totals, GST, item names, quantities, bill numbers, dates, phone numbers, "
                        "addresses, and vendor details, be concise and exact. "
                        "Format multi-item answers as a clean numbered list with one item per line."
                    ),
                },
                {"role": "user", "content": f"Invoice context:\n{context}\n\nQuestion: {question}"},
            ],
            temperature=0,
        )
    except AuthenticationError as exc:
        raise RuntimeError(
            "Groq rejected the API key. Create a new Groq API key, put it in .env as GROQ_API_KEY, "
            "save the file, then restart Streamlit."
        ) from exc

    return response.choices[0].message.content or ""


def save_uploaded_file(uploaded_file) -> Path:
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", uploaded_file.name)
    target_path = INVOICE_DIR / safe_name
    target_path.write_bytes(uploaded_file.getbuffer())
    return target_path


def index_invoice(path: Path) -> tuple[int, str]:
    text = extract_text(path)

    if not text:
        return 0, "No text found. For scanned files, check that Tesseract OCR is installed."

    chunks = chunk_text(path.name, text)
    embeddings = create_embeddings([chunk["text"] for chunk in chunks])
    new_records = [
        VectorRecord(
            invoice_name=chunk["invoice_name"],
            chunk_id=chunk["chunk_id"],
            text=chunk["text"],
            embedding=embedding,
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]

    old_records = [
        record for record in load_vector_store()
        if record.invoice_name != path.name
    ]
    save_vector_store(old_records + new_records)
    return len(new_records), text[:1200]


def render_upload_tab() -> None:
    st.markdown(
        """
        <div class="panel">
            <div class="panel-title">Upload and index invoices</div>
            <div class="panel-help">Add PDF, JPG, PNG, or TIFF invoices. The app extracts text, builds searchable chunks, and stores them locally.</div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([2, 1])

    with left:
        uploaded_files = st.file_uploader(
            "Choose invoice files",
            type=["pdf", "png", "jpg", "jpeg", "webp", "bmp", "tiff"],
            accept_multiple_files=True,
        )

    with right:
        st.markdown("**Supported fields**")
        st.caption("Invoice number, dates, totals, taxes, GST, items, quantity, phone numbers, addresses, seller and buyer details.")

    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("Index invoices", type="primary", use_container_width=False):
        if not uploaded_files:
            st.warning("Please upload at least one invoice.")
            return

        for uploaded_file in uploaded_files:
            with st.spinner(f"Reading {uploaded_file.name}"):
                path = save_uploaded_file(uploaded_file)
                try:
                    chunk_count, preview = index_invoice(path)
                except RuntimeError as exc:
                    st.error(f"{uploaded_file.name}: {exc}")
                    continue

            if chunk_count:
                st.success(f"Indexed {uploaded_file.name} into {chunk_count} searchable chunks.")
                with st.expander(f"Preview: {uploaded_file.name}"):
                    st.text(preview)
            else:
                st.error(f"{uploaded_file.name}: {preview}")


def render_question_tab() -> None:
    records = load_vector_store()

    if not records:
        st.info("Upload and index invoices first, then come back here to ask questions.")
        return

    invoice_names = sorted({record.invoice_name for record in records})
    st.markdown(
        """
        <div class="panel">
            <div class="panel-title">Ask questions</div>
            <div class="panel-help">Ask in normal language. The app retrieves the most relevant invoice text and asks Groq to answer from that context.</div>
        """,
        unsafe_allow_html=True,
    )

    question = st.text_input(
        "Question",
        placeholder="Example: What is the total amount, GST number, bill number, item quantity, or address?",
    )

    with st.expander("Example questions", expanded=False):
        cols = st.columns(2)
        for index, example in enumerate(EXAMPLE_QUESTIONS):
            cols[index % 2].caption(example)

    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("Get answer", type="primary", use_container_width=False):
        if not question.strip():
            st.warning("Please enter a question.")
            return

        with st.spinner("Searching invoice context and asking the model"):
            matches = search_records(records, question)
            context = build_context(matches)

            if is_phone_question(question):
                possible_numbers = extract_possible_phone_numbers(records)
                if possible_numbers:
                    context = (
                        "Possible phone/mobile numbers found by pattern search:\n"
                        + "\n".join(possible_numbers)
                        + "\n\n"
                        + context
                    )

            try:
                answer = answer_with_llm(question, context)
            except RuntimeError as exc:
                st.error(str(exc))
                with st.expander("Retrieved invoice context"):
                    st.text(context)
                return

        display_answer = html.escape(clean_answer_for_display(answer)).replace("\n", "<br>")
        st.markdown(
            f"""
            <div class="answer-box">
                <div class="answer-label">Answer</div>
                <div>{display_answer}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Retrieved invoice context"):
            st.text(context)


def render_manage_tab() -> None:
    records = load_vector_store()
    invoice_names = sorted({record.invoice_name for record in records})

    if not invoice_names:
        st.info("No invoices stored yet.")
        return

    st.markdown(
        """
        <div class="panel">
            <div class="panel-title">Stored invoices</div>
            <div class="panel-help">These files are indexed in the local vector store and available for invoice questions.</div>
        """,
        unsafe_allow_html=True,
    )

    pills = "".join(f'<span class="file-pill">{name}</span>' for name in invoice_names)
    st.markdown(pills, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("Clear vector store"):
        save_vector_store([])
        st.success("Vector store cleared. Uploaded invoice files are still saved in data/invoices.")


def main() -> None:
    ensure_folders()
    st.set_page_config(page_title="Invoice Intelligence System", page_icon="INV", layout="wide")
    records = load_vector_store()
    theme = render_sidebar(records)
    apply_custom_styles(theme)
    render_hero()
    render_status_cards(records)

    if not has_groq_key():
        st.warning(
            "GROQ_API_KEY is not set. The app will still search invoices locally, "
            "but final LLM answers need a Groq API key."
        )

    upload_tab, question_tab, manage_tab = st.tabs(["Upload", "Ask", "Manage"])

    with upload_tab:
        render_upload_tab()

    with question_tab:
        render_question_tab()

    with manage_tab:
        render_manage_tab()


if __name__ == "__main__":
    main()
