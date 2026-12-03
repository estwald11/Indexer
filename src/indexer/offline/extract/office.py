"""Documenti Office moderni (docx, xlsx, pptx). I formati legacy (doc, xls, ppt, rtf, odt, ods)
passano da `legacy.py` (xlrd per .xls, LibreOffice headless per gli altri)."""

from __future__ import annotations

from pathlib import Path

from . import ExtractResult, PageText

MAX_ROWS_PER_SHEET = 5000
MAX_COLS = 200


WORD_X = (".docx", ".docm", ".dotx", ".dotm")
EXCEL_X = (".xlsx", ".xlsm", ".xltx", ".xltm")
POWERPOINT_X = (".pptx", ".pptm", ".ppsx", ".ppsm", ".potx", ".potm")
MUPDF = (".epub", ".mobi", ".fb2", ".xps", ".oxps", ".cbz")
VISIO_X = (".vsdx", ".vsdm", ".vssx", ".vstx")
IWORK = (".pages", ".numbers", ".key")
# no free reader exists: the warning says what to do
NO_READER = {".one": "OneNote: esporta la sezione in PDF per averne il testo",
             ".mpp": "Microsoft Project: esporta il progetto in PDF o Excel per averne il testo"}


def extract_office(path: Path) -> ExtractResult:
    ext = path.suffix.lower()
    if ext in WORD_X + EXCEL_X + POWERPOINT_X:
        reader = _docx if ext in WORD_X else _xlsx if ext in EXCEL_X else _pptx
        try:
            return reader(path)
        except Exception:
            # macro-enabled files, templates and shows: the libraries refuse their content type, the XML is the same
            from .containers import extract_zip_xml

            res = extract_zip_xml(path, method=f"{ext[1:]} (xml)")
            if not res.pages:
                raise
            return res
    if ext in MUPDF:
        from .containers import extract_mupdf

        return extract_mupdf(path)
    if ext in VISIO_X:
        from .containers import extract_zip_xml

        return extract_zip_xml(path, method="visio (xml)")
    if ext in (".djvu", ".djv"):
        return _djvu(path)
    if ext in NO_READER:
        return ExtractResult(method=ext[1:], warning=NO_READER[ext])
    from .legacy import extract_legacy

    if ext in IWORK:
        from .containers import extract_iwork
        from .legacy import find_soffice

        if not find_soffice():
            return extract_iwork(path)
    return extract_legacy(path)


def _djvu(path: Path) -> ExtractResult:
    import shutil
    import subprocess
    import tempfile

    from . import tools
    from .pdf import extract_pdf

    exe = shutil.which("ddjvu")
    if not exe:
        return ExtractResult(method="djvu", needs="djvu", warning=tools.missing_text("djvu"))
    with tempfile.TemporaryDirectory(prefix="indexer_djvu_") as work:
        out = Path(work) / "out.pdf"
        subprocess.run([exe, "-format=pdf", str(path), str(out)], capture_output=True, timeout=600,
                       creationflags=tools.NO_WINDOW)
        res = extract_pdf(out)
    res.method = f"djvu->pdf ({res.method})"
    return res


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
