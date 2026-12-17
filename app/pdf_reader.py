"""PDF text extraction for PromptFirewall using PyMuPDF.

All extracted PDF text is treated strictly as untrusted data and passed to
the firewall analyzer; OCR for image-only PDFs is out of scope.
"""

from __future__ import annotations

from dataclasses import dataclass

import pymupdf

MAX_PDF_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_PDF_PAGES = 30


@dataclass
class PDFExtractResult:
    """Extracted text and metadata from an uploaded PDF."""

    text: str
    page_count: int
    pages_read: int
    truncated: bool


def extract_text_from_pdf_bytes(
    pdf_bytes: bytes,
    max_bytes: int = MAX_PDF_BYTES,
    max_pages: int = MAX_PDF_PAGES,
) -> PDFExtractResult:
    """Extract selectable text from PDF bytes safely within size/page limits."""
    if not pdf_bytes:
        raise ValueError("Uploaded PDF file is empty.")
    if len(pdf_bytes) > max_bytes:
        raise ValueError(f"PDF exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).")

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc

    try:
        page_count = len(doc)
        pages_to_read = min(page_count, max_pages)
        truncated = page_count > max_pages

        chunks: list[str] = []
        for idx in range(pages_to_read):
            page_text = doc[idx].get_text("text") or ""
            if page_text.strip():
                chunks.append(page_text.strip())
    finally:
        doc.close()

    combined = "\n\n".join(chunks).strip()
    if not combined:
        raise ValueError(
            "No selectable text found in PDF. Scanned/image-only PDFs require OCR, which is out of scope."
        )

    return PDFExtractResult(
        text=combined,
        page_count=page_count,
        pages_read=pages_to_read,
        truncated=truncated,
    )
