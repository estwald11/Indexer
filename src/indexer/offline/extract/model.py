"""Building and product models: the names, descriptions and properties they carry. No geometry.

- IFC, STEP (ISO 10303-21, "Part 21" text): a scanner of the statements, pure Python. IFC gives three pages: the
  project (site, buildings, storeys, spaces, people, organisations, application), the elements by type with their
  names, and the property sets with their values. STEP gives the header (author, organisation, system) and the
  products. ``.ifczip`` is a zip with the .ifc inside; ``.ifcxml`` is read as XML.
- IGES: the start section (free text), the global section (author, organisation, file name) and the notes.
- Revit (.rvt .rfa .rte .rft): what can be read without Revit -- the file information (version, central model,
  author) and, for families, the PartAtom (title, category, parameters). The model itself only Revit reads: export
  it to IFC or PDF to have its content in the index.
"""

from __future__ import annotations

import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from . import ExtractResult, PageText, UnsupportedFormat

MAX_BYTES = 400 * 1024 * 1024
MAX_LINES = 30_000

_GUID = re.compile(r"^[0-9A-Za-z_$]{22}$")
# one token at a time: a statement header, a string literal, a typed value, the end of a statement
_TOKENS = re.compile(
    r"(?P<head>(?:#(?P<id>\d+)\s*=\s*)?(?P<type>[A-Z][A-Z0-9_]*)\s*\()"
    r"|'(?P<str>(?:[^']|'')*)'"
    r"|(?P<end>;)", re.S)
_TYPED = re.compile(r"IFC[A-Z]+\(\s*('(?:[^']|'')*'|[^()]*)\)")
_REFS = re.compile(r"#(\d+)")

PROJECT_TYPES = {"IFCPROJECT", "IFCSITE", "IFCBUILDING", "IFCBUILDINGSTOREY", "IFCSPACE", "IFCZONE", "IFCPERSON",
                 "IFCORGANIZATION", "IFCAPPLICATION", "IFCPOSTALADDRESS", "IFCACTORROLE", "IFCFACILITY",
                 "IFCFACILITYPART", "IFCBRIDGE", "IFCROAD", "IFCRAILWAY"}
SKIP_TYPES = {"IFCOWNERHISTORY", "IFCCARTESIANPOINT", "IFCDIRECTION", "IFCAXIS2PLACEMENT3D", "IFCLOCALPLACEMENT",
              "IFCSHAPEREPRESENTATION", "IFCPRODUCTDEFINITIONSHAPE", "IFCGEOMETRICREPRESENTATIONCONTEXT",
              "IFCGEOMETRICREPRESENTATIONSUBCONTEXT", "IFCPRESENTATIONLAYERASSIGNMENT", "IFCSTYLEDITEM",
              "IFCSURFACESTYLE", "IFCCOLOURRGB", "IFCRELDEFINESBYPROPERTIES", "IFCRELCONTAINEDINSPATIALSTRUCTURE",
              "IFCRELAGGREGATES", "IFCRELASSOCIATESMATERIAL", "IFCRELDEFINESBYTYPE", "IFCSIUNIT",
              "IFCCONVERSIONBASEDUNIT", "IFCDIMENSIONALEXPONENTS", "IFCMEASUREWITHUNIT", "IFCUNITASSIGNMENT",
              "IFCRELSPACEBOUNDARY", "IFCRELCONNECTSPATHELEMENTS", "IFCRELFILLSELEMENT", "IFCRELVOIDSELEMENT"}


def decode_step(s: str) -> str:
    """Decode the escapes of a Part 21 string: '' -> ', \\X2\\hhhh\\X0\\ (UTF-16), \\X4\\ (UTF-32), \\X\\hh, \\S\\c."""
    s = s.replace("''", "'")
    if "\\" not in s:
        return s

    def x2(m: re.Match) -> str:
        h = m.group(1)
        try:
            return bytes.fromhex(h).decode("utf-16-be")
        except ValueError:
            return m.group(0)

    def x4(m: re.Match) -> str:
        h = m.group(1)
        try:
            return bytes.fromhex(h).decode("utf-32-be")
        except ValueError:
            return m.group(0)

    s = re.sub(r"\\X2\\([0-9A-Fa-f]+)\\X0\\", x2, s)
    s = re.sub(r"\\X4\\([0-9A-Fa-f]+)\\X0\\", x4, s)
    s = re.sub(r"\\X\\([0-9A-Fa-f]{2})", lambda m: bytes.fromhex(m.group(1)).decode("latin-1"), s)
    s = re.sub(r"\\S\\(.)", lambda m: chr(ord(m.group(1)) + 128), s)
    return s.replace("\\\\", "\\")


def _statements(text: str):
    """(id, TYPE, [strings], raw) for every statement of a Part 21 file, header included."""
    cur_id = cur_type = None
    strings: list[str] = []
    start = 0
    for m in _TOKENS.finditer(text):
        if m.group("head") is not None:
            if cur_type is None:
                cur_id, cur_type, strings, start = m.group("id"), m.group("type"), [], m.start()
        elif m.group("str") is not None:
            if cur_type is not None:
                strings.append(m.group("str"))
        elif cur_type is not None:  # ';'
            yield cur_id, cur_type, strings, text[start:m.end()]
            cur_id = cur_type = None


def _clean(strings: list[str]) -> list[str]:
    out = []
    for s in strings:
        s = decode_step(s).strip()
        if s and s != "$" and not _GUID.match(s) and any(ch.isalnum() for ch in s):
            out.append(" ".join(s.split()))
    return out


def _read_text(path: Path) -> str:
    if path.stat().st_size > MAX_BYTES:
        raise UnsupportedFormat(f"modello oltre {MAX_BYTES // (1024 * 1024)} MB")
    raw = path.read_bytes()
    return raw.decode("utf-8", errors="replace") if raw[:3] == b"\xef\xbb\xbf" else raw.decode("latin-1")


def _counted(lines: list[str]) -> list[str]:
    c = Counter(lines)
    return [f"{ln} (x{n})" if n > 1 else ln for ln, n in c.items()][:MAX_LINES]


def extract_part21(text: str, method: str) -> ExtractResult:
    res = ExtractResult(method=method, kind="cad")
    header: list[str] = []
    project: list[str] = []
    elements: dict[str, list[str]] = defaultdict(list)
    props: dict[str, str] = {}
    psets: list[tuple[str, list[str]]] = []
    schema = None
    for sid, typ, strings, raw in _statements(text):
        if sid is None:  # HEADER section: FILE_DESCRIPTION, FILE_NAME, FILE_SCHEMA
            vals = _clean(strings)
            if typ == "FILE_SCHEMA" and vals:
                schema = vals[0]
            elif vals:
                header.append(f"{typ}: " + " | ".join(vals))
            continue
        if typ in SKIP_TYPES:
            continue
        if typ == "IFCPROPERTYSINGLEVALUE" or typ == "IFCPROPERTYENUMERATEDVALUE":
            vals = _clean(strings[:1])
            body = raw[raw.index("(") + 1:]
            typed = [decode_step(v.strip("'")) for v in _TYPED.findall(body)]
            value = ", ".join(v for v in typed if v and v != "$") or ", ".join(_clean(strings[1:]))
            if vals:
                props[sid] = f"{vals[0]} = {value}" if value else vals[0]
            continue
        if typ in ("IFCPROPERTYSET", "IFCELEMENTQUANTITY"):
            vals = _clean(strings)
            name = next((v for v in vals), typ)
            refs = _REFS.findall(raw[raw.find("(", raw.find("(") + 1):]) if "(" in raw else []
            psets.append((name, refs))
            continue
        vals = _clean(strings)
        if not vals:
            continue
        line = " | ".join(dict.fromkeys(vals))
        if typ in PROJECT_TYPES:
            project.append(f"{typ}: {line}")
        else:
            elements[typ].append(line)
    if schema:
        res.meta["schema"] = schema
    pages: list[str] = []
    if header or project:
        pages.append("\n".join(["## Progetto e file", *header, *_counted(project)]))
    if elements:
        body: list[str] = ["## Elementi"]
        for typ in sorted(elements):
            body.append(f"### {typ} ({len(elements[typ])})")
            body += _counted(elements[typ])
        pages.append("\n".join(body))
    if psets:
        body = ["## Proprietà"]
        seen: Counter[str] = Counter()
        for name, refs in psets:
            values = [props[r] for r in refs if r in props]
            if values:
                seen[f"{name}: " + "; ".join(values)] += 1
        body += [f"{ln} (x{n})" if n > 1 else ln for ln, n in seen.items()][:MAX_LINES]
        if len(body) > 1:
            pages.append("\n".join(body))
    for i, p in enumerate(pages, 1):
        res.pages.append(PageText(i, p))
    return res


def extract_iges(path: Path) -> ExtractResult:
    res = ExtractResult(method="iges", kind="cad")
    start: list[str] = []
    glob_: list[str] = []
    params: list[str] = []
    with open(path, encoding="latin-1", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if len(line) < 73:
                continue
            sec = line[72]
            if sec == "S":
                start.append(line[:72].rstrip())
            elif sec == "G":
                glob_.append(line[:72])
            elif sec == "P":
                params.append(line[:64])

    def hollerith(data: str) -> list[str]:
        out, i = [], 0
        for m in re.finditer(r"(\d+)H", data):
            if m.start() < i:
                continue
            n = int(m.group(1))
            s = data[m.end():m.end() + n].strip()
            i = m.end() + n
            if s and any(ch.isalpha() for ch in s):
                out.append(s)
        return out

    text = ["## Intestazione", *[s for s in start if s.strip()], *hollerith("".join(glob_))]
    notes = hollerith("".join(params))
    if notes:
        text += ["## Note", *_counted(notes)]
    res.pages.append(PageText(1, "\n".join(text)))
    return res


def extract_revit(path: Path) -> ExtractResult:
    import olefile

    from .containers import xml_text

    if not olefile.isOleFile(str(path)):
        raise UnsupportedFormat("non è un file Revit")
    res = ExtractResult(method="revit", kind="cad",
                        warning="del modello Revit si leggono solo le informazioni di file: esportalo in IFC o PDF "
                                "per averne il contenuto")
    parts: list[str] = []
    with olefile.OleFileIO(str(path)) as ole:
        if ole.exists("BasicFileInfo"):
            raw = ole.openstream("BasicFileInfo").read()
            text = raw.decode("utf-16-le", errors="ignore")
            runs = [r.strip() for r in re.findall(r"[\w\s.,:;/\\()\-'àèéìòù]{4,}", text) if r.strip()]
            if runs:
                parts += ["## Informazioni del file", *dict.fromkeys(runs)]
        if ole.exists("PartAtom"):
            parts += ["## Famiglia", xml_text(ole.openstream("PartAtom").read())]
        try:
            meta = ole.get_metadata()
            for k in ("title", "subject", "author", "last_saved_by", "comments"):
                v = getattr(meta, k, None)
                if v:
                    parts.append(f"{k}: {v.decode('utf-8', 'replace') if isinstance(v, bytes) else v}")
        except Exception:
            pass
    if parts:
        res.pages.append(PageText(1, "\n".join(parts)))
    return res


def extract_model(path: Path) -> ExtractResult:
    ext = path.suffix.lower()
    if ext in (".ifc", ".stp", ".step", ".p21"):
        return extract_part21(_read_text(path), ext[1:])
    if ext == ".ifczip":
        with zipfile.ZipFile(path) as zf:
            inner = next((i for i in zf.infolist() if i.filename.lower().endswith((".ifc", ".ifcxml"))), None)
            if inner is None:
                raise UnsupportedFormat("nessun .ifc nell'archivio")
            if inner.file_size > MAX_BYTES:
                raise UnsupportedFormat(f"modello oltre {MAX_BYTES // (1024 * 1024)} MB")
            raw = zf.read(inner)
        if inner.filename.lower().endswith(".ifcxml"):
            from .containers import xml_text

            return ExtractResult(method="ifczip(xml)", kind="cad", pages=[PageText(1, xml_text(raw))])
        return extract_part21(raw.decode("utf-8", errors="replace"), "ifczip")
    if ext == ".ifcxml":
        from .containers import xml_text

        return ExtractResult(method="ifcxml", kind="cad", pages=[PageText(1, xml_text(path.read_bytes()))])
    if ext in (".iges", ".igs"):
        return extract_iges(path)
    if ext in (".rvt", ".rfa", ".rte", ".rft"):
        return extract_revit(path)
    raise UnsupportedFormat(ext)
