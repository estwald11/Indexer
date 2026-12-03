"""Drawings and building models: what text they carry.

- DXF: read with ezdxf (recover mode for damaged files). One page per layout: model space first, then every paper
  space sheet by its name. TEXT, MTEXT, block attributes (title blocks: "TAG: value"), text inside blocks, dimension
  overrides, leaders, tables; then the layer names and the drawing properties.
- DWG/DWT: converted to DXF by the first converter found -- ODA File Converter, LibreDWG's dwg2dxf, AutoCAD's
  accoreconsole -- then read as DXF. Without any, the drawing is catalogued and says what is missing.
- DWF/DWFx: packages of XML (and XPS pages for DWFx): sheet names, properties, the text of the pages.
- IFC, STEP, IGES and Revit: model.py.

The same text repeated hundreds of times (a door tag, a room label) is written once with its count.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from . import ExtractResult, PageText, UnsupportedFormat
from . import tools as _tools

CONVERT_TIMEOUT_S = 300
MAX_LINES_PER_PAGE = 20_000
MAX_BLOCK_DEPTH = 4


def extract_cad(path: Path) -> ExtractResult:
    ext = path.suffix.lower()
    if ext == ".dxf":
        return extract_dxf(path)
    if ext in (".dwg", ".dwt"):
        return extract_dwg(path)
    if ext in (".dwf", ".dwfx"):
        return extract_dwf(path)
    from . import model

    return model.extract_model(path)


# --- DXF --------------------------------------------------------------------------------------------------------------

class _Lines:
    """Lines in first-seen order, each once, with how many times it appeared."""

    def __init__(self) -> None:
        self.count: Counter[str] = Counter()

    def add(self, text: str | None) -> None:
        if not text:
            return
        for ln in str(text).replace("\r", "\n").split("\n"):
            ln = " ".join(ln.split())
            if ln and any(ch.isalnum() for ch in ln):
                self.count[ln] += 1

    def render(self) -> list[str]:
        out = [f"{ln} (x{n})" if n > 1 else ln for ln, n in self.count.items()]
        return out[:MAX_LINES_PER_PAGE]


def _plain(entity) -> str:
    t = entity.dxftype()
    try:
        if t == "MTEXT":
            return entity.plain_text()
        if t in ("TEXT", "ATTRIB", "ATTDEF"):
            return entity.plain_text() if hasattr(entity, "plain_text") else entity.dxf.text
    except Exception:
        pass
    return str(entity.dxf.get("text", "") or "")


def _collect(entities, lines: _Lines, depth: int = 0) -> None:
    for e in entities:
        t = e.dxftype()
        try:
            if t in ("TEXT", "MTEXT"):
                lines.add(_plain(e))
            elif t == "INSERT":
                for a in getattr(e, "attribs", []) or []:
                    value = _plain(a).strip()
                    if value:
                        lines.add(f"{a.dxf.tag}: {value}")
                if depth < MAX_BLOCK_DEPTH:
                    block = e.block()
                    if block is not None and not block.block.is_xref:
                        _collect((b for b in block if b.dxftype() != "ATTDEF"), lines, depth + 1)
            elif t == "DIMENSION":
                override = (e.dxf.get("text", "") or "").strip()
                if override and override not in ("<>", " "):
                    lines.add(override.replace("<>", "").strip() or override)
            elif t == "MULTILEADER":
                ctx = getattr(e, "context", None)
                mtext = getattr(ctx, "mtext", None) if ctx is not None else None
                if mtext is not None:
                    from ezdxf.tools.text import plain_mtext

                    lines.add(plain_mtext(mtext.default_content))
            elif t in ("ACAD_TABLE", "TABLE") and depth < MAX_BLOCK_DEPTH:
                _collect(e.virtual_entities(), lines, depth + 1)
        except Exception:
            continue


def _open_dxf(path: Path):
    import ezdxf
    from ezdxf import recover

    try:
        return ezdxf.readfile(str(path)), None
    except ezdxf.DXFStructureError:
        doc, auditor = recover.readfile(str(path))
        return doc, ("DXF danneggiato, letto in modalità di recupero" if auditor.has_errors else None)


def extract_dxf(path: Path, method: str = "dxf") -> ExtractResult:
    doc, warning = _open_dxf(path)
    res = ExtractResult(method=method, warning=warning, kind="cad")
    layouts = [doc.modelspace()] + [lay for lay in doc.layouts if lay.name.lower() != "model"]
    page_no = 0
    for layout in layouts:
        lines = _Lines()
        _collect(layout, lines)
        body = lines.render()
        if not body:
            continue
        page_no += 1
        name = "Spazio modello" if layout.name.lower() == "model" else f"Layout: {layout.name}"
        res.pages.append(PageText(page_no, "\n".join([f"## {name}", *body])))
    info: list[str] = []
    try:
        props = [f"{k}: {v}" for k, v in doc.header.custom_vars if str(v).strip()]
        if props:
            info += ["Proprietà del disegno:", *props]
    except Exception:
        pass
    layers = sorted({lay.dxf.name for lay in doc.layers if lay.dxf.name not in ("0", "Defpoints")})
    if layers:
        info.append("Layer: " + ", ".join(layers))
    xrefs = sorted({b.block.dxf.get("xref_path", "") for b in doc.blocks if b.block.is_xref} - {""})
    if xrefs:
        info.append("Riferimenti esterni: " + ", ".join(xrefs))
    if info:
        res.pages.append(PageText(page_no + 1, "\n".join(["## Informazioni del disegno", *info])))
    res.meta["layouts"] = [lay.name for lay in layouts]
    res.meta["dxf_version"] = doc.dxfversion
    return res


# --- DWG: conversion to DXF -------------------------------------------------------------------------------------------

def _run(cmd: list[str], cwd: str | None = None) -> None:
    try:
        subprocess.run(cmd, capture_output=True, timeout=CONVERT_TIMEOUT_S, check=False, cwd=cwd,
                       creationflags=_tools.NO_WINDOW)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"conversione oltre {CONVERT_TIMEOUT_S} s") from exc


def _via_oda(exe: str, src: Path, work: Path) -> Path | None:
    out = work / "out"
    out.mkdir()
    # input folder, output folder, output version, output type, recurse, audit, filter
    _run([exe, str(src.parent), str(out), "ACAD2018", "DXF", "0", "1", src.name])
    got = next(out.glob("*.dxf"), None)
    return got


def _via_libredwg(exe: str, src: Path, work: Path) -> Path | None:
    dst = work / "out.dxf"
    _run([exe, "-y", "-o", str(dst), str(src)])
    return dst if dst.exists() and dst.stat().st_size > 0 else None


def _via_autocad(exe: str, src: Path, work: Path) -> Path | None:
    dst = work / "out.dxf"
    script = work / "dxfout.scr"
    # DXFOUT on the command line: file name, then the precision (16 = full); FILEDIA 0 keeps dialogs away
    script.write_text(f'FILEDIA 0\n_.DXFOUT "{dst}" 16\n_.QUIT _Y\n', encoding="utf-8")
    _run([exe, "/i", str(src), "/s", str(script), "/l", "en-US"], cwd=str(work))
    return dst if dst.exists() and dst.stat().st_size > 0 else None


def convert_dwg(path: Path) -> tuple[Path, str, Path] | None:
    """(DXF, converter name, temporary folder to remove), or None if no converter is installed."""
    converters = [(n, f, exe) for n, f, exe in (("oda", _via_oda, _tools.oda()),
                                                 ("libredwg", _via_libredwg, _tools.dwg2dxf()),
                                                 ("autocad", _via_autocad, _tools.accoreconsole())) if exe]
    if not converters:
        return None
    errors: list[str] = []
    for name, fn, exe in converters:
        work = Path(tempfile.mkdtemp(prefix="indexer_dwg_"))
        src_dir = work / "in"
        src_dir.mkdir()
        # short ASCII name: converters choke on long paths and on accents
        src = src_dir / ("disegno" + path.suffix.lower())
        shutil.copyfile(str(path), str(src))
        try:
            got = fn(exe, src, work)
        except Exception as exc:
            got = None
            errors.append(f"{name}: {exc}")
        if got is not None:
            return got, name, work
        shutil.rmtree(work, ignore_errors=True)
        errors.append(f"{name}: nessun DXF prodotto")
    raise RuntimeError("conversione DWG non riuscita (" + "; ".join(errors) + ")")


def _dwg_header(path: Path) -> str | None:
    """The AutoCAD release of a DWG, from its first six bytes."""
    versions = {"AC1009": "R12", "AC1012": "R13", "AC1014": "R14", "AC1015": "2000", "AC1018": "2004",
                "AC1021": "2007", "AC1024": "2010", "AC1027": "2013", "AC1032": "2018"}
    try:
        head = path.read_bytes()[:6].decode("ascii", "replace")
    except OSError:
        return None
    return versions.get(head, head if head.startswith("AC") else None)


def extract_dwg(path: Path) -> ExtractResult:
    version = _dwg_header(path)
    if version is None:
        raise UnsupportedFormat("non è un file DWG")
    got = convert_dwg(path)
    if got is None:
        res = ExtractResult(method="dwg", kind="cad", needs="dwg", warning=_tools.missing_text("dwg"))
        res.meta["dwg_version"] = version
        return res
    dxf, name, work = got
    try:
        res = extract_dxf(dxf, method=f"dwg->dxf ({name})")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    res.meta["dwg_version"] = version
    return res


# --- DWF / DWFx -------------------------------------------------------------------------------------------------------

def extract_dwf(path: Path) -> ExtractResult:
    from .containers import xml_text

    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:  # DWF before version 6 is not a package: only the name is known
        raise UnsupportedFormat("DWF in formato precedente alla versione 6") from exc
    res = ExtractResult(method=path.suffix.lower()[1:], kind="cad")
    with zf:
        pages: list[str] = []
        props: list[str] = []
        for info in zf.infolist():
            low = info.filename.lower()
            if info.is_dir() or info.file_size > 50 * 1024 * 1024:
                continue
            if low.endswith((".fpage", ".xaml")):
                text = xml_text(zf.read(info), attributes=("UnicodeString",))
                if text.strip():
                    pages.append(text)
            elif low.endswith(".xml") and ("descriptor" in low or "manifest" in low or "properties" in low
                                           or "corepropert" in low):
                text = xml_text(zf.read(info), attributes=("name", "value", "title", "Title"))
                if text.strip():
                    props.append(text)
    for i, text in enumerate(pages, 1):
        res.pages.append(PageText(i, text))
    if props:
        lines = _Lines()
        for p in props:
            lines.add(p)
        res.pages.append(PageText(len(pages) + 1, "\n".join(["## Proprietà", *lines.render()])))
    return res
