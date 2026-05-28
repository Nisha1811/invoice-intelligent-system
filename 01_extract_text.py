"""
Step 1: Extract text from invoices.

Supports:
- PDF invoices with selectable text using pypdf
- Image invoices using OCR with pytesseract

Install Tesseract OCR on your system for image OCR:
https://github.com/tesseract-ocr/tesseract
"""

from pathlib import Path
from typing import Iterable

from PIL import Image
from pypdf import PdfReader
import pytesseract


SUPPORTED_PDF = {".pdf"}
SUPPORTED_IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}


def extract_text_from_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append(f"\n--- Page {page_number} ---\n{text}")

    return "\n".join(pages).strip()


def extract_text_from_image(path: Path) -> str:
    image = Image.open(path)
    return pytesseract.image_to_string(image).strip()


def extract_text(path: str | Path) -> str:
    invoice_path = Path(path)
    suffix = invoice_path.suffix.lower()

    if suffix in SUPPORTED_PDF:
        return extract_text_from_pdf(invoice_path)

    if suffix in SUPPORTED_IMAGE:
        return extract_text_from_image(invoice_path)

    raise ValueError(f"Unsupported file type: {invoice_path.suffix}")


def extract_many(paths: Iterable[str | Path]) -> dict[str, str]:
    return {Path(path).name: extract_text(path) for path in paths}


if __name__ == "__main__":
    file_path = input("Enter invoice PDF/image path: ").strip('" ')
    print(extract_text(file_path))
