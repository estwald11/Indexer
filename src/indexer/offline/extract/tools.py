"""The external programs and optional libraries some formats need, found once per process.

Every one is optional: without it the files that need it are indexed without text, carry the name of what is
missing (``ExtractResult.needs``, kept in the document's meta as ``_manca``) and are read again by the first build
that finds it. ``available()`` is the fingerprint a build compares against.
"""

from __future__ import annotations

import functools
import glob
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

from ..settings import get_settings

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# what each missing piece is called in warnings, and how one gets it
DESCRIZIONI = {
    "tesseract": "Tesseract OCR (scansioni e immagini)",
    "libreoffice": "LibreOffice (.doc .ppt .rtf .odt .pub .vsd .wpd e simili)",
    "dwg": "un convertitore DWG: ODA File Converter, LibreDWG o AutoCAD (disegni .dwg)",
    "archivi": "bsdtar o 7-Zip (.7z .rar .cab .iso)",
    "audio": "faster-whisper (trascrizione di audio e video)",
    "pst": "libpff-python (archivi Outlook .pst .ost)",
    "heic": "pillow-heif (foto .heic)",
    "djvu": "DjVuLibre (documenti .djvu)",
}


def _first(candidates: list[str]) -> str | None:
    for pattern in candidates:
        hits = sorted(glob.glob(os.path.expandvars(pattern)), reverse=True)  # newest version first
        for h in hits:
            if Path(h).is_file():
                return h
    return None


def _configured(value: str) -> str | bool | None:
    """A path from the settings: the path if it exists, None if it does not, False if nothing is configured."""
    if not value:
        return False
    return value if Path(value).exists() else None


@functools.cache
def oda() -> str | None:
    got = _configured(get_settings().oda_cmd)
    if got is not False:
        return got or None
    return shutil.which("ODAFileConverter") or _first([
        r"C:\Program Files\ODA\ODAFileConverter*\ODAFileConverter.exe",
        r"C:\Program Files (x86)\ODA\ODAFileConverter*\ODAFileConverter.exe",
        "/usr/bin/ODAFileConverter", "/usr/local/bin/ODAFileConverter",
        "/Applications/ODAFileConverter.app/Contents/MacOS/ODAFileConverter",
    ])


@functools.cache
def dwg2dxf() -> str | None:
    got = _configured(get_settings().dwg2dxf_cmd)
    if got is not False:
        return got or None
    return shutil.which("dwg2dxf") or _first([r"C:\Program Files\LibreDWG\dwg2dxf.exe", "/usr/bin/dwg2dxf",
                                              "/usr/local/bin/dwg2dxf", "/opt/homebrew/bin/dwg2dxf"])


@functools.cache
def accoreconsole() -> str | None:
    got = _configured(get_settings().acad_cmd)
    if got is not False:
        return got or None
    if sys.platform != "win32":
        return None
    exe = _first([r"C:\Program Files\Autodesk\AutoCAD 20*\accoreconsole.exe"])
    return exe if exe and _acad_works(exe) else None


ACAD_PROBE_S = 60
ACAD_PROBE_DAYS = 7


def _acad_works(exe: str) -> bool:
    """Whether AutoCAD's console runs a script here: without a valid licence it starts and waits forever. Tried once
    (a minute at most) and remembered for a week in the temporary folder, per AutoCAD version."""
    import json
    import tempfile
    import time

    st = Path(exe).stat()
    key = f"{exe}|{int(st.st_mtime)}"
    cache = Path(tempfile.gettempdir()) / "indexer_acad_probe.json"
    try:
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("key") == key and time.time() - saved.get("at", 0) < ACAD_PROBE_DAYS * 86400:
            return bool(saved.get("ok"))
    except (OSError, ValueError):
        pass
    ok = False
    work = Path(tempfile.mkdtemp(prefix="indexer_acad_"))
    try:
        script = work / "prova.scr"
        script.write_text('(princ "INDEXER-PRONTO")\n_.QUIT\n', encoding="ascii")
        proc = subprocess.Popen([exe, "/s", str(script), "/l", "en-US"], stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, cwd=str(work), creationflags=NO_WINDOW)
        try:
            out, _ = proc.communicate(timeout=ACAD_PROBE_S)
            ok = "INDEXER-PRONTO" in out.replace(b"\x00", b"").decode("utf-8", "ignore")
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
    except OSError:
        ok = False
    finally:
        shutil.rmtree(work, ignore_errors=True)
    try:
        cache.write_text(json.dumps({"key": key, "at": time.time(), "ok": ok}), encoding="utf-8")
    except OSError:
        pass
    return ok


def dwg() -> bool:
    return bool(oda() or dwg2dxf() or accoreconsole())


@functools.cache
def archiver() -> tuple[str, str] | None:
    """(kind, path) of a program that unpacks .7z .rar .cab .iso: ('bsdtar', ...) or ('7z', ...)."""
    s = get_settings().archive_cmd
    if s:
        if not Path(s).exists():
            return None
        return ("7z" if "7z" in Path(s).name.lower() else "bsdtar", s)
    candidates: list[str] = []
    if sys.platform == "win32":  # Windows 10/11 ship libarchive's bsdtar as tar.exe; Git's tar is GNU tar
        candidates.append(os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "System32", "tar.exe"))
    candidates += [p for p in (shutil.which("bsdtar"), shutil.which("tar")) if p]
    for c in candidates:
        if Path(c).exists() and _is_bsdtar(c):
            return ("bsdtar", c)
    seven = shutil.which("7z") or shutil.which("7zz") or shutil.which("7za") or _first([
        r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"])
    return ("7z", seven) if seven else None


def _is_bsdtar(cmd: str) -> bool:
    try:
        r = subprocess.run([cmd, "--version"], capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW)
    except Exception:
        return False
    return "bsdtar" in (r.stdout or "") or "libarchive" in (r.stdout or "")


def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def available() -> dict[str, bool]:
    """What this process can read now, by the names in ``DESCRIZIONI``."""
    from . import ocr
    from .legacy import find_soffice

    s = get_settings()
    return {
        "tesseract": ocr.available(),
        "libreoffice": bool(find_soffice()),
        "dwg": dwg(),
        "archivi": archiver() is not None,
        "audio": s.audio and has_module("faster_whisper"),
        "pst": has_module("pypff"),
        "heic": has_module("pillow_heif"),
        "djvu": shutil.which("ddjvu") is not None,
    }


def missing_text(needs: str) -> str:
    return f"manca {DESCRIZIONI.get(needs, needs)}"
