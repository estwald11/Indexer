"""Text extraction from files. One entry point: ``extract_file``.

Ported from archivio-core (``archivio.extract``), the extraction layer of Project Browser. Every extractor returns an
``ExtractResult`` with the text per page (or the equivalent unit: sheet, slide, message) and, for mail and archives,
the child files to index as documents of their own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_ws_re = re.compile(r"[ \t \f\v]{2,}")
_nl_re = re.compile(r"\n{3,}")
_has_word_re = re.compile(r"\w", re.U)


def normalize_text(text: str) -> str:
    """Collapse layout spacing (tables, columns), drop punctuation-only lines and runs of blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(chr(0), "")
    lines = [_ws_re.sub(" ", ln).strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln == "" or _has_word_re.search(ln)]
    return _nl_re.sub("\n\n", "\n".join(lines)).strip()


@dataclass
class PageText:
    page_no: int
    text: str
    ocr: bool = False
    ocr_conf: float | None = None


@dataclass
class ChildFile:
    name: str            # attachment or zip member name
    data: bytes | None   # content; None if too big or unreadable
    ext: str


@dataclass
class ExtractResult:
    pages: list[PageText] = field(default_factory=list)
    method: str = "none"
    title: str | None = None
    meta: dict = field(default_factory=dict)
    children: list[ChildFile] = field(default_factory=list)
    warning: str | None = None
    kind: str | None = None             # what the file turned out to be, when not what its extension says
    needs: str | None = None            # the missing program or library (tools.DESCRIZIONI) that would read it
    no_text: str | None = None          # why a file has no text by nature (a program, a 3D model): catalogue only

    @property
    def text_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)

    @property
    def ocr_pages(self) -> int:
        return sum(1 for p in self.pages if p.ocr)


class UnsupportedFormat(Exception):
    pass


# Raised when what the readers can read changes: documents catalogued or left without text by an older version are
# read again once (build.py compares it with the `_lettore` a document was read with).
READER_VERSION = 2


def extract_file(path: Path, kind: str) -> ExtractResult:
    """Extract the text of ``path`` according to its kind (catalog.KINDS). ``other``: what the content says it is."""
    from . import archive, cad, generic, image, mail, media, office, pdf, signed, text

    if kind == "pdf":
        res = pdf.extract_pdf(path)
    elif kind == "image":
        res = image.extract_image(path)
    elif kind == "office":
        res = office.extract_office(path)
    elif kind == "mail":
        res = mail.extract_mail(path)
    elif kind == "text":
        res = text.extract_text(path)
    elif kind == "archive":
        res = archive.extract_archive(path)
    elif kind == "cad":
        res = cad.extract_cad(path)
    elif kind == "media":
        res = media.extract_media(path)
    elif kind == "signed":
        res = signed.extract_signed(path)
    elif kind == "other":
        res = generic.extract_unknown(path)
    else:
        raise UnsupportedFormat(kind)
    for pg in res.pages:
        pg.text = normalize_text(pg.text)
    return res
