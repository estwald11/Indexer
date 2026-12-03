"""Formati Office legacy (.doc, .xls, .ppt, .rtf, .odt, .ods).

- .xls: lettura diretta con xlrd (puro Python).
- .doc/.ppt/.rtf/.odt/.ods: conversione al formato moderno con LibreOffice headless (gratuito), poi i lettori
  già presenti; se LibreOffice manca, per i .doc c'è un lettore di riserva puro Python (piece table OLE).
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
from pathlib import Path

from ..settings import get_settings
from . import ExtractResult, PageText, UnsupportedFormat

MAX_ROWS_PER_SHEET = 5000
MAX_COLS = 200
SOFFICE_TIMEOUT_S = 180

_SOFFICE_CANDIDATES = [
    r"C:\Program Files\LibreOffice\program\soffice.exe",
    r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    "/usr/bin/soffice",
    "/usr/lib/libreoffice/program/soffice",
    "/Applications/LibreOffice.app/Contents/MacOS/soffice",
]

_WRITER = (".doc", ".dot", ".rtf", ".odt", ".ott", ".fodt", ".sxw", ".wpd", ".wps", ".wri", ".abw", ".hwp", ".lwp",
           ".cwk", ".pages")
_CALC = (".ods", ".ots", ".fods", ".sxc", ".xlt", ".xlsb", ".123", ".wk1", ".wks", ".dbf", ".dif", ".slk", ".numbers")
_IMPRESS = (".ppt", ".pps", ".pot", ".odp", ".otp", ".fodp", ".sxi", ".key")
_DRAW = (".odg", ".sxd", ".vsd", ".vdx", ".pub")  # drawings and layouts: to PDF, which keeps where the text sits
_TARGET = {**dict.fromkeys(_WRITER, "docx"), **dict.fromkeys(_CALC, "xlsx"), **dict.fromkeys(_IMPRESS, "pptx"),
           **dict.fromkeys(_DRAW, "pdf")}
# packages of XML: without LibreOffice their XML is read directly
_ZIP_BASED = (".odt", ".ott", ".ods", ".ots", ".odp", ".otp", ".odg", ".sxw", ".sxc", ".sxi", ".sxd")
_local = threading.local()


def find_soffice() -> str | None:
    s = get_settings()
    if s.soffice_cmd:
        return s.soffice_cmd if Path(s.soffice_cmd).exists() else None
    for c in _SOFFICE_CANDIDATES:
        if Path(c).exists():
            return c
    return shutil.which("soffice") or shutil.which("soffice.exe")


def _profile_dir() -> Path:
    """Un profilo LibreOffice per thread: istanze concorrenti senza conflitti sul lock del profilo."""
    d = getattr(_local, "profile", None)
    if d is None:
        d = Path(tempfile.gettempdir()) / "archivio_lo" / f"profile_{os.getpid()}_{threading.get_ident()}"
        d.mkdir(parents=True, exist_ok=True)
        _local.profile = d
    return d


def convert_with_soffice(path: Path, target_ext: str) -> Path:
    """Converte `path` nel formato `target_ext` (es. 'docx') in una cartella temporanea. Restituisce il file convertito.
    Il chiamante elimina la cartella (parent del risultato)."""
    soffice = find_soffice()
    if not soffice:
        raise UnsupportedFormat("LibreOffice non trovato (ARCHIVIO_SOFFICE_CMD)")
    work = Path(tempfile.mkdtemp(prefix="archivio_conv_"))
    # copia con nome corto: LibreOffice non gestisce i percorsi estesi \\?\ né quelli oltre 260 caratteri
    src = work / ("in" + path.suffix.lower())
    shutil.copyfile(str(path), str(src))
    profile = _profile_dir().as_uri()
    cmd = [soffice, f"-env:UserInstallation={profile}", "--headless", "--norestore", "--nologo",
           "--convert-to", target_ext, "--outdir", str(work), str(src)]
    try:
        subprocess.run(cmd, capture_output=True, timeout=SOFFICE_TIMEOUT_S, check=False,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as exc:
        shutil.rmtree(work, ignore_errors=True)
        raise RuntimeError(f"LibreOffice non ha risposto entro {SOFFICE_TIMEOUT_S} s") from exc
    out = work / f"in.{target_ext}"
    if not out.exists():
        shutil.rmtree(work, ignore_errors=True)
        raise RuntimeError("LibreOffice non ha prodotto il file convertito")
    return out


def extract_legacy(path: Path) -> ExtractResult:
    ext = path.suffix.lower()
    if ext == ".xls":
        return _xls(path)
    target = _TARGET.get(ext)
    if not target:
        raise UnsupportedFormat(f"formato legacy non supportato: {ext}")
    from .office import extract_office

    try:
        out = convert_with_soffice(path, target)
    except UnsupportedFormat:
        if ext == ".doc":
            return _doc_fallback(path)
        if ext == ".rtf":
            return ExtractResult(method="rtf (senza LibreOffice)", pages=[PageText(1, rtf_to_text(path.read_bytes()))])
        if ext in _ZIP_BASED:
            from .containers import extract_zip_xml

            return extract_zip_xml(path, method=f"{ext[1:]} (xml, senza LibreOffice)")
        if ext in (".fodt", ".fods", ".fodp"):
            from .containers import xml_text

            return ExtractResult(method=f"{ext[1:]} (xml)", pages=[PageText(1, xml_text(path.read_bytes()))])
        from . import tools

        return ExtractResult(method=ext[1:], needs="libreoffice", warning=tools.missing_text("libreoffice"))
    try:
        if target == "pdf":
            from .pdf import extract_pdf

            res = extract_pdf(out)
        else:
            res = extract_office(out)
    finally:
        shutil.rmtree(out.parent, ignore_errors=True)
    res.method = f"{ext[1:]}->{res.method} (libreoffice)"
    return res


# --- .xls -------------------------------------------------------------------------------------

def _xls(path: Path) -> ExtractResult:
    import xlrd

    res = ExtractResult(method="xls")
    wb = xlrd.open_workbook(str(path), on_demand=True, formatting_info=False)
    try:
        names = wb.sheet_names()
        for idx, name in enumerate(names):
            sh = wb.sheet_by_index(idx)
            lines = [f"## Foglio: {name}"]
            for r in range(min(sh.nrows, MAX_ROWS_PER_SHEET)):
                vals = []
                for c in range(min(sh.ncols, MAX_COLS)):
                    cell = sh.cell(r, c)
                    v = cell.value
                    if cell.ctype == xlrd.XL_CELL_DATE:
                        try:
                            v = xlrd.xldate.xldate_as_datetime(v, wb.datemode).date().isoformat()
                        except Exception:
                            pass
                    elif cell.ctype == xlrd.XL_CELL_NUMBER and float(v).is_integer():
                        v = int(v)
                    elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
                        v = "vero" if v else "falso"
                    elif cell.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK):
                        v = ""
                    vals.append(str(v).strip())
                if any(vals):
                    while vals and vals[-1] == "":
                        vals.pop()
                    lines.append(" | ".join(vals))
            if sh.nrows > MAX_ROWS_PER_SHEET:
                lines.append(f"... (foglio troncato a {MAX_ROWS_PER_SHEET} righe)")
                res.warning = "fogli troncati"
            res.pages.append(PageText(idx + 1, "\n".join(lines)))
            wb.unload_sheet(idx)
        res.meta["sheets"] = names
    finally:
        wb.release_resources()
    return res


# --- .doc senza LibreOffice: piece table del formato Word binario -----------------------------

def _doc_fallback(path: Path) -> ExtractResult:
    import olefile

    with olefile.OleFileIO(str(path)) as ole:
        if not ole.exists("WordDocument"):
            raise UnsupportedFormat("non è un documento Word binario")
        word = ole.openstream("WordDocument").read()
        flags = struct.unpack_from("<H", word, 0x0A)[0]
        table_name = "1Table" if flags & 0x0200 else "0Table"
        if not ole.exists(table_name):
            raise UnsupportedFormat("tabella dei frammenti mancante")
        table = ole.openstream(table_name).read()
    fc_clx, lcb_clx = struct.unpack_from("<II", word, 0x01A2)
    clx = table[fc_clx:fc_clx + lcb_clx]
    # salta eventuali Prc (0x01 + dimensione), fino al Pcdt (0x02)
    pos = 0
    while pos < len(clx) and clx[pos] == 0x01:
        pos += 3 + struct.unpack_from("<H", clx, pos + 1)[0]
    if pos >= len(clx) or clx[pos] != 0x02:
        raise UnsupportedFormat("piece table non riconosciuta")
    lcb = struct.unpack_from("<I", clx, pos + 1)[0]
    plc = clx[pos + 5:pos + 5 + lcb]
    n = (len(plc) - 4) // 12
    cps = [struct.unpack_from("<I", plc, 4 * i)[0] for i in range(n + 1)]
    out: list[str] = []
    for i in range(n):
        fc_raw = struct.unpack_from("<I", plc, 4 * (n + 1) + 8 * i + 2)[0]
        length = cps[i + 1] - cps[i]
        if fc_raw & 0x40000000:  # testo a 8 bit (cp1252), offset compresso
            start = (fc_raw & ~0x40000000) // 2
            out.append(word[start:start + length].decode("cp1252", errors="replace"))
        else:
            out.append(word[fc_raw:fc_raw + 2 * length].decode("utf-16-le", errors="replace"))
    text = "".join(out)
    # caratteri di controllo di Word: fine paragrafo (13), celle (7), tab, campi (19/20/21), interruzioni
    text = text.replace("\r", "\n").replace("\x07", " | ").replace("\x0b", "\n").replace("\x0c", "\n")
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    res = ExtractResult(method="doc (lettore di riserva)")
    res.warning = "testo estratto senza LibreOffice: impaginazione approssimativa"
    res.pages.append(PageText(1, text))
    return res


# --- .rtf senza LibreOffice: le parole di controllo tolte, i gruppi non di testo saltati ------------------------------

_RTF_SKIP = {"fonttbl", "colortbl", "stylesheet", "info", "pict", "object", "header", "footer", "headerl", "headerr",
             "footerl", "footerr", "themedata", "colorschememapping", "datastore", "latentstyles", "listtable",
             "listoverridetable", "rsidtbl", "generator", "xmlnstbl", "mmathPr", "filetbl", "revtbl", "bkmkstart",
             "bkmkend", "fldinst", "pgdsctbl", "operator", "nonshppict", "blipuid"}
_RTF_TOKEN = re.compile(r"\\([a-zA-Z]+)(-?\d+)? ?|\\'([0-9a-fA-F]{2})|\\([^a-zA-Z])|([{}])|([^\\{}]+)", re.S)


def rtf_to_text(raw: bytes) -> str:
    text = raw.decode("latin-1")
    m = re.search(r"\\ansicpg(\d+)", text)
    codepage = f"cp{m.group(1)}" if m else "cp1252"
    out: list[str] = []
    stack: list[tuple[bool, int]] = []
    skip, uc, pending_skip = False, 1, 0
    for word, arg, hexch, sym, brace, plain in _RTF_TOKEN.findall(text):
        if brace == "{":
            stack.append((skip, uc))
        elif brace == "}":
            skip, uc = stack.pop() if stack else (False, 1)
        elif sym:
            if sym == "*":
                skip = True
            elif sym in "\\{}" and not skip:
                out.append(sym)
            elif sym == "~" and not skip:
                out.append(" ")
            elif sym in "\r\n" and not skip:
                out.append("\n")
        elif hexch:
            if pending_skip:
                pending_skip -= 1
            elif not skip:
                out.append(bytes([int(hexch, 16)]).decode(codepage, "replace"))
        elif word:
            if word in _RTF_SKIP:
                skip = True
            elif word == "uc":
                uc = int(arg or 1)
            elif word == "u" and not skip:
                n = int(arg or 0)
                out.append(chr(n + 65536 if n < 0 else n))
                pending_skip = uc
            elif word in ("par", "line", "row", "sect", "page") and not skip:
                out.append("\n")
            elif word in ("tab", "cell") and not skip:
                out.append(" | " if word == "cell" else "\t")
        elif plain:
            if pending_skip:
                drop = min(pending_skip, len(plain))
                plain, pending_skip = plain[drop:], pending_skip - drop
            if not skip:
                out.append(plain.replace("\r", "").replace("\n", ""))
    return "".join(out).strip()
