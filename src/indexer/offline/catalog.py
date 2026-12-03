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

# Every file is read, except those that carry no text by nature: for them only the catalogue entry (name, date,
# size) is recorded, with the reason. A file whose extension is unknown (or missing) is read for what its content
# turns out to be (extract/generic.py): text, a PDF, an image, a zip-based document, a database.
_NO_TEXT_GROUPS = {
    "modello 3D: solo geometria, nessun testo": (
        ".skp", ".3ds", ".obj", ".stl", ".sat", ".nwd", ".nwc", ".nwf", ".pln", ".pla", ".3dm", ".fbx", ".dae",
        ".blend", ".max", ".ply", ".glb", ".gltf", ".3mf", ".x_t", ".x_b", ".sldprt", ".sldasm", ".ipt", ".iam",
        ".catpart", ".catproduct", ".prt", ".asm", ".rcp", ".rcs", ".las", ".laz", ".e57", ".pts"),
    "copia di sicurezza o file di lavoro di un programma": (".bak", ".sv$", ".dwl", ".dwl2", ".ac$", ".lck", ".err"),
    "programma o libreria": (
        ".exe", ".dll", ".msi", ".msp", ".sys", ".so", ".dylib", ".lib", ".a", ".o", ".pyc", ".pyd", ".class",
        ".jar", ".apk", ".appx", ".msix", ".cab", ".ocx", ".cpl", ".drv", ".efi", ".bin"),
    "collegamento": (".lnk",),
    "carattere tipografico": (".ttf", ".otf", ".woff", ".woff2", ".fon", ".shx", ".pfb"),
    "immagine disco o macchina virtuale": (".iso", ".img", ".vhd", ".vhdx", ".vmdk", ".dmg", ".ova", ".qcow2"),
    "indice o cache di un programma": (".idx", ".cache", ".ds_store", ".tlb", ".pdb", ".ilk", ".suo"),
}
NO_TEXT_EXT: dict[str, str] = {ext: why for why, exts in _NO_TEXT_GROUPS.items() for ext in exts}
CATALOG_ONLY_EXT = set(NO_TEXT_EXT)  # the old name, kept for callers

PDF_EXT = {".pdf", ".ai"}  # Illustrator files saved PDF-compatible (the default) open as PDF
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".tif", ".tiff", ".bmp", ".gif", ".webp", ".heic", ".heif",
             ".avif", ".jp2", ".j2k", ".psd", ".pcx", ".tga", ".ico"}
OFFICE_EXT = {
    ".docx", ".docm", ".dotx", ".dotm", ".xlsx", ".xlsm", ".xltx", ".xltm", ".pptx", ".pptm", ".ppsx", ".ppsm",
    ".potx", ".potm",
    ".doc", ".dot", ".xls", ".xlt", ".xlsb", ".ppt", ".pps", ".pot", ".rtf", ".odt", ".ods", ".odp", ".odg", ".fodt",
    ".fods", ".fodp", ".ott", ".ots", ".otp", ".sxw", ".sxc", ".sxi", ".sxd", ".wpd", ".wps", ".wri", ".pub", ".vsd",
    ".vsdx", ".vsdm", ".vdx", ".vssx", ".vstx", ".pages", ".numbers", ".key", ".abw", ".hwp", ".123", ".wk1",
    ".wks", ".dbf", ".dif", ".slk", ".lwp", ".cwk", ".mpp", ".one",
    ".epub", ".mobi", ".fb2", ".xps", ".oxps", ".cbz", ".djvu", ".djv"}
MAIL_EXT = {".msg", ".eml", ".emlx", ".mbox", ".mbx", ".pst", ".ost"}
TEXT_EXT = {
    ".txt", ".text", ".md", ".markdown", ".mdx", ".rst", ".adoc", ".org", ".tex", ".bib", ".csv", ".tsv", ".psv",
    ".json", ".jsonl", ".ndjson", ".geojson", ".ipynb", ".xml", ".xsd", ".xsl", ".xslt", ".wsdl", ".rss", ".atom",
    ".kml", ".gpx", ".svg", ".html", ".htm", ".xhtml", ".mht", ".mhtml", ".log", ".yaml", ".yml", ".toml", ".ini",
    ".cfg", ".conf", ".config", ".properties", ".url", ".vcf", ".ics", ".srt", ".vtt", ".nfo", ".lst", ".prn",
    ".py", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".vue", ".java", ".kt", ".swift", ".go", ".rs", ".rb", ".php",
    ".pl", ".lua", ".r", ".m", ".c", ".cc", ".cpp", ".h", ".hpp", ".cs", ".vb", ".vbs", ".bas", ".sql", ".css",
    ".scss", ".less", ".bat", ".cmd", ".ps1", ".psm1", ".sh", ".bash", ".zsh", ".lsp", ".scr", ".dcl", ".mnu",
    ".gcode", ".nc", ".f90", ".resx", ".csproj", ".sln", ".gradle", ".xfdf", ".fdf", ".sub", ".asc"}
ARCHIVE_EXT = {".zip", ".zipx", ".7z", ".rar", ".tar", ".tgz", ".gz", ".bz2", ".tbz2", ".xz", ".txz", ".lzh",
               ".arj", ".z"}
# Drawings and building models: text, attributes and title blocks of DWG/DXF, names and properties of IFC and STEP
CAD_EXT = {".dwg", ".dwt", ".dxf", ".dwf", ".dwfx", ".ifc", ".ifczip", ".ifcxml", ".stp", ".step", ".p21", ".iges",
           ".igs", ".rvt", ".rfa", ".rte", ".rft"}
MEDIA_EXT = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac", ".wma", ".amr", ".aif", ".aiff",
             ".mp4", ".m4v", ".mov", ".avi", ".mkv", ".wmv", ".webm", ".mpg", ".mpeg", ".3gp", ".mts", ".m2ts"}
SIGNED_EXT = {".p7m", ".m7m", ".tsd"}  # Italian digitally signed files (CAdES): the signed document is inside

KINDS = ("pdf", "image", "office", "mail", "text", "archive", "cad", "media", "signed", "other")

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
    if ext in CAD_EXT:
        return "cad"
    if ext in MEDIA_EXT:
        return "media"
    if ext in SIGNED_EXT:
        return "signed"
    return "other"


def no_text_reason(ext: str) -> str | None:
    """Why a file with this extension is only catalogued, or None if it is read."""
    return NO_TEXT_EXT.get(ext.lower())


def is_hidden_or_temp(name: str) -> bool:
    """Files never indexed: hidden, Office lock/temp files (~$..., ~WRL....tmp), half downloads, LibreOffice locks."""
    low = name.lower()
    return (name.startswith(("~$", ".")) or low.startswith("~wrl") or low.endswith(TEMP_SUFFIXES)
            or low.endswith("#") or low in {"thumbs.db", "desktop.ini"})


@dataclass(frozen=True)
class FileClass:
    collection: str      # first folder level ("" for files at the root)
    folder: str          # parent folder, relative to the root, '/'-separated
    kind: str            # one of KINDS
    read_content: bool   # False = catalogue only (no text by nature: see no_text_reason)


def classify(rel_path: str) -> FileClass:
    main, _, child = rel_path.partition("!/")
    p = PurePosixPath(main)
    parts = p.parts
    ext = PurePath(child or main).suffix.lower()
    kind = kind_of(ext)
    collection = parts[0] if len(parts) > 1 else ""
    folder = str(p.parent) if len(parts) > 1 else ""
    return FileClass(collection=collection, folder=folder, kind=kind, read_content=ext not in NO_TEXT_EXT)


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
