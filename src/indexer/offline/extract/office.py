"""Documenti Office moderni (docx, xlsx, pptx). I formati legacy (doc, xls, ppt, rtf, odt, ods)
passano da `legacy.py` (xlrd per .xls, LibreOffice headless per gli altri)."""

from __future__ import annotations

from pathlib import Path

from . import ExtractResult, PageText

MAX_ROWS_PER_SHEET = 5000
MAX_COLS = 200


def extract_office(path: Path) -> ExtractResult:
    ext = path.suffix.lower()
    if ext == ".docx":
        return _docx(path)
    if ext in (".xlsx", ".xlsm"):
        return _xlsx(path)
    if ext == ".pptx":
        return _pptx(path)
    from .legacy import extract_legacy

    return extract_legacy(path)


def _docx(path: Path) -> ExtractResult:
    import docx
    from docx.document import Document as _Doc
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d: _Doc = docx.Document(str(path))
    parts: list[str] = []
    body = d.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            p = Paragraph(child, d)
            t = p.text.strip()
            if not t:
                continue
            style = (p.style.name or "").lower() if p.style is not None else ""
            parts.append(("## " + t) if style.startswith("heading") or style.startswith("titolo") else t)
        elif child.tag == qn("w:tbl"):
            tbl = Table(child, d)
            for row in tbl.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
            parts.append("")
    core = d.core_properties
    res = ExtractResult(method="docx", title=(core.title or "").strip() or None)
    res.meta = {k: str(v) for k, v in {"author": core.author, "created": core.created, "modified": core.modified}.items() if v}
    res.pages.append(PageText(1, "\n".join(parts).strip()))
    return res


def _xlsx(path: Path) -> ExtractResult:
    import openpyxl

    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    res = ExtractResult(method="xlsx")
    try:
        for idx, ws in enumerate(wb.worksheets):
            lines = [f"## Foglio: {ws.title}"]
            for r, row in enumerate(ws.iter_rows(values_only=True)):
                if r >= MAX_ROWS_PER_SHEET:
                    lines.append(f"... (foglio troncato a {MAX_ROWS_PER_SHEET} righe)")
                    res.warning = "fogli troncati"
                    break
                vals = ["" if v is None else str(v).strip() for v in row[:MAX_COLS]]
                if any(vals):
                    while vals and vals[-1] == "":
                        vals.pop()
                    lines.append(" | ".join(vals))
            res.pages.append(PageText(idx + 1, "\n".join(lines)))
        res.meta["sheets"] = [ws.title for ws in wb.worksheets]
    finally:
        wb.close()
    return res


def _pptx(path: Path) -> ExtractResult:
    from pptx import Presentation

    prs = Presentation(str(path))
    res = ExtractResult(method="pptx")
    for idx, slide in enumerate(prs.slides):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                t = shape.text_frame.text.strip()
                if t:
                    parts.append(t)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            n = slide.notes_slide.notes_text_frame.text.strip()
            if n:
                parts.append("Note: " + n)
        res.pages.append(PageText(idx + 1, "\n".join(parts)))
    return res
