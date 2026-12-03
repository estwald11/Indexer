"""Documents that are packages of XML, and those PyMuPDF opens like a PDF.

- ``xml_text``: the text of an XML document, element by element; with ``attributes``, also the values of those
  attributes (XPS glyphs keep their text in ``UnicodeString``).
- ``extract_zip_xml``: any zip-based document no other reader knows (OPC like .vsdx/.3mf, ODF like .odg, DWFx...):
  the text of its XML parts, one page per part that has some. Visio pages come in page order.
- ``extract_iwork``: Apple Pages / Numbers / Keynote: the PDF preview they keep inside, when there is one.
- ``extract_mupdf``: EPUB, MOBI, FB2, XPS, OXPS, CBZ: PyMuPDF reads them page by page, like a PDF (with OCR for
  pages that are pictures).
"""

from __future__ import annotations

import re
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET

from . import ExtractResult, PageText, UnsupportedFormat

MAX_PART_BYTES = 50 * 1024 * 1024
MAX_PARTS = 2000
_NUM = re.compile(r"(\d+)")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def xml_text(raw: bytes | str, attributes: tuple[str, ...] = ()) -> str:
    """The readable text of an XML document: one line per element with text. Leaf elements with a short name
    and a value become "Name: value" (an invoice's <Denominazione>Rossi</Denominazione> -> "Denominazione: Rossi")."""
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        return re.sub(r"<[^>]+>", " ", text)
    lines: list[str] = []
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        for a in attributes:
            v = el.attrib.get(a)
            if v and v.strip():
                lines.append(v.strip())
        t = (el.text or "").strip()
        if t:
            name = _local(el.tag)
            if len(el) == 0 and len(t) < 200 and name.lower() not in ("p", "span", "t", "text", "a", "li", "td",
                                                                       "div", "run", "r", "s"):
                lines.append(f"{name}: {t}")
            else:
                lines.append(t)
        tail = (el.tail or "").strip()
        if tail:
            lines.append(tail)
    return "\n".join(lines)


def _part_order(name: str) -> tuple:
    return tuple(int(n) if n.isdigit() else n for n in _NUM.split(name))


def extract_zip_xml(path: Path, method: str = "zip-xml", kind: str | None = None) -> ExtractResult:
    res = ExtractResult(method=method, kind=kind)
    with zipfile.ZipFile(path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir() and i.file_size <= MAX_PART_BYTES
                 and PurePosixPath(i.filename).suffix.lower() in (".xml", ".fpage", ".xaml", ".xhtml", ".html", ".htm",
                                                                  ".svg", ".kml")
                 and "_rels/" not in i.filename and "[Content_Types]" not in i.filename
                 and not i.filename.lower().endswith(("theme1.xml", "styles.xml", "settings.xml", "fonttable.xml"))]
        infos.sort(key=lambda i: _part_order(i.filename))
        n = 0
        for info in infos[:MAX_PARTS]:
            raw = zf.read(info)
            if info.filename.lower().endswith((".html", ".htm", ".xhtml")):
                from .text import html_to_text

                text = html_to_text(raw.decode("utf-8", "replace"))
            else:
                text = xml_text(raw, attributes=("UnicodeString",))
            # parts that are only numbers and identifiers (geometry, relationships) are not text
            words = re.findall(r"[^\W\d_]{3,}", text)
            if len(words) < 2:
                continue
            n += 1
            res.pages.append(PageText(n, f"## {info.filename}\n{text}"))
    return res


def extract_iwork(path: Path) -> ExtractResult:
    from .pdf import extract_pdf

    with zipfile.ZipFile(path) as zf:
        preview = next((n for n in zf.namelist() if n.lower().endswith("preview.pdf")), None)
        if preview is None:
            raise UnsupportedFormat("documento iWork senza anteprima PDF: va esportato da Pages/Numbers/Keynote")
        with tempfile.TemporaryDirectory(prefix="indexer_iwork_") as work:
            out = Path(work) / "preview.pdf"
            out.write_bytes(zf.read(preview))
            res = extract_pdf(out)
    res.method = f"{path.suffix.lower()[1:]}->anteprima pdf"
    res.kind = "office"
    return res


def extract_mupdf(path: Path) -> ExtractResult:
    """Formats PyMuPDF opens: read with the PDF reader (text layer, then OCR for picture pages)."""
    from .pdf import extract_pdf

    res = extract_pdf(path)
    res.method = f"{path.suffix.lower()[1:]} ({res.method})"
    return res
