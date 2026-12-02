"""What a file is, from its path alone: kind, whether its content is read, where it sits, and the date it carries.

Ported from archivio-core (``archivio.classify``) without the department-specific folder codes: here the first folder
level is the *collection* (a project, a customer, a year: whatever the data folder is organised by) and the rest of
the path is the folder. Nothing is inferred that the path does not say.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from pathlib import PurePath, PurePosixPath

# Extensions whose content is never read: only the catalogue entry (name, date, size) is recorded.
CATALOG_ONLY_EXT = {
    ".dwg", ".dxf", ".dwf", ".dwt", ".bak", ".sv$", ".ifc", ".rvt", ".rfa", ".rte", ".nwd", ".nwc", ".nwf",
    ".pln", ".pla", ".skp", ".3ds", ".obj", ".stl", ".step", ".stp", ".iges", ".igs", ".sat",
    ".mp4", ".mov", ".avi", ".mkv", ".mp3", ".wav", ".m4a",
    ".exe", ".dll", ".msi", ".iso", ".bin", ".db", ".lnk", ".url", ".ini", ".tmp", ".ds_store",
    ".sqlite", ".sqlite3", ".idx",
}
PDF_EXT = {".pdf"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
OFFICE_EXT = {".docx", ".xlsx", ".xlsm", ".pptx", ".doc", ".xls", ".ppt", ".rtf", ".odt", ".ods", ".odp"}
MAIL_EXT = {".msg", ".eml"}
TEXT_EXT = {".txt", ".md", ".csv", ".tsv", ".json", ".xml", ".html", ".htm", ".log", ".yaml", ".yml", ".ini",
            ".py", ".js", ".ts", ".java", ".c", ".cpp", ".h", ".cs", ".sql", ".rst", ".tex"}
ARCHIVE_EXT = {".zip"}

TEMP_SUFFIXES = (".tmp", ".temp", ".part", ".partial", ".crdownload", ".download", ".~tmp", ".swp")


def kind_of(ext: str) -> str:
    ext = ext.lower()
    if ext in PDF_EXT:
        return "pdf"
    if ext in IMAGE_EXT:
        return "image"
    if ext in OFFICE_EXT:
        return "office"
    if ext in MAIL_EXT:
        return "mail"
    if ext in TEXT_EXT:
        return "text"
    if ext in ARCHIVE_EXT:
        return "archive"
    return "other"


def is_hidden_or_temp(name: str) -> bool:
    """Files never indexed: hidden, Office lock/temp files (~$..., ~WRL....tmp), half downloads, LibreOffice locks."""
    low = name.lower()
    return (name.startswith(("~$", ".")) or low.startswith("~wrl") or low.endswith(TEMP_SUFFIXES)
            or low.endswith("#") or low in {"thumbs.db", "desktop.ini"})


@dataclass(frozen=True)
class FileClass:
    collection: str      # first folder level ("" for files at the root)
    folder: str          # parent folder, relative to the root, '/'-separated
    kind: str            # pdf | image | office | mail | text | archive | other
    read_content: bool   # False = catalogue only


def classify(rel_path: str) -> FileClass:
    main, _, child = rel_path.partition("!/")
    p = PurePosixPath(main)
    parts = p.parts
    ext = PurePath(child or main).suffix.lower()
    kind = kind_of(ext)
    collection = parts[0] if len(parts) > 1 else ""
    folder = str(p.parent) if len(parts) > 1 else ""
    return FileClass(collection=collection, folder=folder, kind=kind,
                     read_content=kind != "other" and ext not in CATALOG_ONLY_EXT)


# --- the date a document carries -------------------------------------------------------------------------------------
# A temporal question ("the offers of March 2025") is about the date of the document, not of the copy on disk: a
# folder copied last week has every mtime at last week. In order of trust: a date in the file name, the date of a
# mail, the creation date in PDF metadata, the EXIF date of a photo; the modification time only as a last resort.

_NAME_ISO = re.compile(r"(?<!\d)((?:19|20)\d\d)[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])(?!\d)")
_NAME_EU = re.compile(r"(?<!\d)(0?[1-9]|[12]\d|3[01])[-_.](0?[1-9]|1[0-2])[-_.]((?:19|20)\d\d)(?!\d)")
_PDF_DATE = re.compile(r"D:((?:19|20)\d\d)(\d\d)(\d\d)")


def _ok(y: int, m: int, d: int) -> date | None:
    try:
        out = date(y, m, d)
    except ValueError:
        return None
    return out if out <= date.today() else None


def date_from_name(name: str) -> date | None:
    m = _NAME_ISO.search(name)
    if m:
        got = _ok(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if got:
            return got
    m = _NAME_EU.search(name)
    if m:
        return _ok(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    return None


def document_date(file_name: str, kind: str, meta: dict, mtime: datetime) -> tuple[date, str]:
    """(date, source) for a document: source is one of name | mail | pdf | exif | mtime."""
    got = date_from_name(file_name)
    if got:
        return got, "name"
    if kind == "mail" and meta.get("date"):
        try:
            return parsedate_to_datetime(str(meta["date"])).date(), "mail"
        except (TypeError, ValueError, IndexError):
            try:
                return datetime.fromisoformat(str(meta["date"])[:19]).date(), "mail"
            except ValueError:
                pass
    for key in ("creationDate", "modDate"):
        m = _PDF_DATE.match(str(meta.get(key) or ""))
        if m:
            got = _ok(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if got:
                return got, "pdf"
    m = re.match(r"((?:19|20)\d\d):(\d\d):(\d\d)", str(meta.get("exif_datetime") or ""))
    if m:
        got = _ok(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if got:
            return got, "exif"
    return mtime.date(), "mtime"
