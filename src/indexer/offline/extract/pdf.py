"""PDF: native text with PyMuPDF; OCR for the pages without a text layer (scans)."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
from PIL import Image

from ..settings import get_settings
from . import ExtractResult, PageText
from . import ocr as _ocr


def needs_ocr(text: str) -> bool:
    return len(text) < get_settings().ocr_min_text_chars


def render_for_ocr(page) -> Image.Image:
    s = get_settings()
    # A0/A1 sheets exported to PDF: at 250 dpi they would be hundreds of megapixels for a title block
    side_pt = max(page.rect.width, page.rect.height) or 1
    dpi = min(s.ocr_dpi, int(s.ocr_max_side_px * 72 / side_pt))
    pix = page.get_pixmap(dpi=max(dpi, 50), colorspace=pymupdf.csGRAY)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def extract_pdf(path: Path) -> ExtractResult:
    s = get_settings()
    result = ExtractResult(method="pdf_text")
    ocr_used = 0
    ocr_ok = _ocr.available()
    skipped = 0
    with pymupdf.open(path) as doc:
        meta = doc.metadata or {}
        result.title = (meta.get("title") or "").strip() or None
        result.meta = {k: v for k, v in meta.items() if v}
        result.meta["page_count"] = doc.page_count
        for page in doc:
            text = page.get_text("text", sort=True).strip()
            if not needs_ocr(text):
                result.pages.append(PageText(page.number + 1, text))
                continue
            if not ocr_ok:
                skipped += 1
                result.pages.append(PageText(page.number + 1, text))
                continue
            if ocr_used >= s.ocr_max_pages:
                result.pages.append(PageText(page.number + 1, text))
                result.warning = f"OCR interrotto dopo {s.ocr_max_pages} pagine"
                continue
            try:
                ocr_text, conf = _ocr.ocr_image(render_for_ocr(page))
                ocr_used += 1
                merged = (text + "\n" + ocr_text).strip() if text else ocr_text
                result.pages.append(PageText(page.number + 1, merged, ocr=True, ocr_conf=conf))
            except Exception as exc:
                result.pages.append(PageText(page.number + 1, text))
                result.warning = f"OCR fallito a pagina {page.number + 1}: {exc}"
    if skipped:
        result.warning = f"{skipped} pagine scansionate senza testo (Tesseract OCR non installato)"
        result.needs = "tesseract"
    if ocr_used:
        result.method = "pdf_text+ocr" if any(not p.ocr for p in result.pages if p.text) else "pdf_ocr"
    return result
