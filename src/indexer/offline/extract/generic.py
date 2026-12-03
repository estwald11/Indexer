"""Files whose extension says nothing (unknown, missing, wrong): read for what their content is.

The first bytes decide: a PDF, an image, a zip-based document or archive, an OLE file (old Office, Outlook, Revit),
a signed file, a SQLite database, audio or video -- each goes to its reader. Then text: no NUL bytes and mostly
printable once decoded. What is left is a binary format no reader knows: catalogued, with the reason.

SQLite databases (.db .sqlite ...) are read here too: every table with its columns and the first rows.
"""

from __future__ import annotations

import sqlite3
import zipfile
from pathlib import Path

from . import ExtractResult, PageText

HEAD = 8192
SQLITE_MAX_ROWS = 2000
SQLITE_MAX_TABLES = 200

_MAGIC: list[tuple[bytes, int, str]] = [
    (b"%PDF", 0, "pdf"),
    (b"\x89PNG", 0, "image"), (b"\xff\xd8\xff", 0, "image"), (b"GIF8", 0, "image"), (b"II*\x00", 0, "image"),
    (b"MM\x00*", 0, "image"), (b"BM", 0, "image"),
    (b"Rar!", 0, "archive"), (b"7z\xbc\xaf\x27\x1c", 0, "archive"), (b"\x1f\x8b", 0, "archive"),
    (b"BZh", 0, "archive"), (b"\xfd7zXZ", 0, "archive"), (b"ustar", 257, "archive"),
    (b"SQLite format 3\x00", 0, "sqlite"),
    (b"ID3", 0, "media"), (b"OggS", 0, "media"), (b"fLaC", 0, "media"), (b"\x1aE\xdf\xa3", 0, "media"),
    (b"ftyp", 4, "media"),
    (b"AC10", 0, "cad"), (b"ISO-10303-21", 0, "cad"),
    (b"{\\rtf", 0, "office"),
    (b"From ", 0, "mail"),
]


def sniff_kind(head: bytes) -> str | None:
    """What the first bytes say the file is (a kind of catalog.KINDS, or 'sqlite' / 'ole' / 'zip'), or None."""
    if head[4:8] == b"ftyp" and head[8:12] in (b"heic", b"heix", b"hevc", b"mif1", b"msf1", b"avif"):
        return "image"
    for magic, offset, kind in _MAGIC:
        if head[offset:offset + len(magic)] == magic:
            return kind
    if head[:4] == b"RIFF":
        return "image" if head[8:12] == b"WEBP" else "media"
    if head[:4] == b"PK\x03\x04":
        return "zip"
    if head[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        return "ole"
    if head[:1] == b"\x30" and b"\x06\x09\x2a\x86\x48\x86\xf7\x0d\x01\x07\x02" in head[:64]:
        return "signed"  # DER ContentInfo with the OID of pkcs7-signedData
    if looks_like_text(head):
        return "text"
    return None


def looks_like_text(head: bytes) -> bool:
    if not head:
        return False
    if head[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return True  # UTF-16 with BOM
    if b"\x00" in head:
        return False
    try:
        text = head.decode("utf-8")
    except UnicodeDecodeError as exc:
        if exc.start < len(head) - 4:  # not just a character cut at the end of the sample
            text = head.decode("cp1252", errors="replace")
        else:
            text = head[:exc.start].decode("utf-8")
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\r\n\t")
    return printable / max(1, len(text)) > 0.95


def _with_suffix(path: Path, suffix: str) -> tuple[Path, str]:
    """A copy-free way to hand a file to a reader that needs the right extension: a hard link or a copy in a
    temporary folder. Returns (path, folder to remove)."""
    import os
    import shutil
    import tempfile

    work = tempfile.mkdtemp(prefix="indexer_any_")
    target = Path(work) / ("file" + suffix)
    try:
        os.link(path, target)
    except OSError:
        shutil.copyfile(path, target)
    return target, work


def _delegate(path: Path, kind: str, suffix: str) -> ExtractResult:
    import shutil

    from . import extract_file

    target, work = _with_suffix(path, suffix)
    try:
        res = extract_file(target, kind)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    res.kind = res.kind or kind
    return res


def _zip_kind(path: Path) -> tuple[str, str]:
    """(kind, extension to read it as) of a zip-based file."""
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            mimetype = zf.read("mimetype").decode("ascii", "ignore").strip() if "mimetype" in names else ""
    except zipfile.BadZipFile:
        return "other", ""
    if "word/document.xml" in names:
        return "office", ".docx"
    if "xl/workbook.xml" in names:
        return "office", ".xlsx"
    if "ppt/presentation.xml" in names:
        return "office", ".pptx"
    if "visio/document.xml" in names:
        return "office", ".vsdx"
    if mimetype == "application/epub+zip":
        return "office", ".epub"
    if mimetype.startswith("application/vnd.oasis.opendocument"):
        return "office", {"text": ".odt", "spreadsheet": ".ods", "presentation": ".odp"}.get(
            mimetype.rsplit(".", 1)[-1].split("-")[0], ".odg")
    if "[Content_Types].xml" in names or mimetype:
        return "xmlzip", ""
    return "archive", ".zip"


def extract_unknown(path: Path) -> ExtractResult:
    with open(path, "rb") as f:
        head = f.read(HEAD)
    if not head:
        return ExtractResult(method="vuoto", no_text="file vuoto")
    kind = sniff_kind(head)
    if kind == "sqlite":
        return extract_sqlite(path)
    if kind == "zip":
        zkind, suffix = _zip_kind(path)
        if zkind == "xmlzip":
            from .containers import extract_zip_xml

            return extract_zip_xml(path, kind="office")
        return _delegate(path, zkind, suffix)
    if kind == "ole":
        return _ole(path)
    if kind == "text":
        from .text import extract_text

        res = extract_text(path)
        res.kind = "text"
        return res
    if kind is not None:
        suffix = {"pdf": ".pdf", "image": ".heic" if head[4:8] == b"ftyp" else ".png", "media": ".mp4",
                  "office": ".rtf", "mail": ".mbox",
                  "signed": ".p7m"}.get(kind, "")
        if kind == "archive":
            suffix = (".rar" if head[:4] == b"Rar!" else ".7z" if head[:2] == b"7z" else ".gz" if head[:2] == b"\x1f\x8b"
                      else ".bz2" if head[:3] == b"BZh" else ".xz" if head[:3] == b"\xfd7z" else ".tar")
        if kind == "cad":
            suffix = ".dwg" if head[:4] == b"AC10" else ".stp"
        return _delegate(path, kind, suffix)
    ext = path.suffix.lower() or "senza estensione"
    return ExtractResult(method="sconosciuto", no_text=f"formato binario non riconosciuto ({ext})")


def _ole(path: Path) -> ExtractResult:
    """OLE compound files: Word/Excel/PowerPoint 97-2003, Outlook .msg, Revit, Visio... by their streams."""
    import olefile

    with olefile.OleFileIO(str(path)) as ole:
        streams = {"/".join(s) for s in ole.listdir()}
    if "WordDocument" in streams:
        return _delegate(path, "office", ".doc")
    if "Workbook" in streams or "Book" in streams:
        return _delegate(path, "office", ".xls")
    if "PowerPoint Document" in streams:
        return _delegate(path, "office", ".ppt")
    if any(s.startswith("__substg1.0_") for s in streams):
        return _delegate(path, "mail", ".msg")
    if "BasicFileInfo" in streams:
        return _delegate(path, "cad", ".rvt")
    if "VisioDocument" in streams:
        return _delegate(path, "office", ".vsd")
    if "Quill/QuillSub/CONTENTS" in streams or "Contents" in streams:
        return _delegate(path, "office", ".pub")
    res = ExtractResult(method="ole")
    try:
        with olefile.OleFileIO(str(path)) as ole:
            meta = ole.get_metadata()
        parts = []
        for k in ("title", "subject", "author", "keywords", "comments", "last_saved_by", "company"):
            v = getattr(meta, k, None)
            if v:
                parts.append(f"{k}: {v.decode('cp1252', 'replace') if isinstance(v, bytes) else v}")
        if parts:
            res.pages.append(PageText(1, "\n".join(parts)))
            res.warning = "file OLE di formato non riconosciuto: lette solo le proprietà"
            return res
    except Exception:
        pass
    res.no_text = "file OLE di formato non riconosciuto"
    return res


def extract_sqlite(path: Path) -> ExtractResult:
    res = ExtractResult(method="sqlite", kind="other")
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as conn:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        for i, t in enumerate(tables[:SQLITE_MAX_TABLES], 1):
            try:
                cur = conn.execute(f'SELECT * FROM "{t}" LIMIT {SQLITE_MAX_ROWS}')
            except sqlite3.DatabaseError:
                continue
            cols = [d[0] for d in cur.description or []]
            lines = [f"## Tabella: {t}", " | ".join(cols)]
            for row in cur:
                vals = ["" if v is None else (f"<{len(v)} byte>" if isinstance(v, bytes) else str(v)) for v in row]
                lines.append(" | ".join(v.replace("\n", " ")[:500] for v in vals))
            res.pages.append(PageText(i, "\n".join(lines)))
    if len(tables) > SQLITE_MAX_TABLES:
        res.warning = f"lette le prime {SQLITE_MAX_TABLES} tabelle di {len(tables)}"
    return res
