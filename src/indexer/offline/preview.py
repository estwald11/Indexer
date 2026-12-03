"""Anteprima leggibile di Word, Excel e mail, come HTML costruito qui (tutto il testo è escapato: nessun HTML del
documento arriva al browser).

Ogni blocco (paragrafo, riga di tabella o di foglio, campo della mail) porta data-b con il suo numero: il passaggio
citato si segna sul blocco che contiene di più la frase copiata o, in mancanza, la frase della risposta, con gli
stessi criteri delle pagine PDF (locate.py). La "pagina" è quella dell'indice: 1 per Word e mail, il numero del
foglio per Excel. Viene da Project Agent (archivio/preview.py)
la usa la vista delle fonti (fonti.py).
"""

from __future__ import annotations

import datetime as dt
import io
import shutil
import tempfile
from html import escape
from pathlib import Path

from .locate import _tokens, _weight, context_ok, frammenti

WORD = {".docx", ".docm", ".doc", ".rtf", ".odt"}
EXCEL = {".xlsx", ".xlsm", ".xls", ".ods"}
MAIL = {".msg", ".eml"}
PREVIEW_EXTS = WORD | EXCEL | MAIL

MAX_ROWS = 2000
MAX_COLS = 60
MAX_BLOCKS = 6000


class Blocks:
    """HTML in costruzione con i testi dei blocchi, per trovare il passaggio citato."""

    def __init__(self) -> None:
        self.html: list[str] = []
        self.texts: list[str] = []

    def add(self, tag: str, inner_html: str, text: str, cls: str = "") -> None:
        n = len(self.texts)
        self.texts.append(text)
        c = f' class="{cls}"' if cls else ""
        self.html.append(f'<{tag} data-b="{n}"{c}>{inner_html}</{tag}>')

    def raw(self, s: str) -> None:
        self.html.append(s)


def _t(s) -> str:
    return escape(str(s or ""))


# --- Word -------------------------------------------------------------------------------------

def _word(data: bytes, b: Blocks) -> None:
    import docx
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(io.BytesIO(data))
    for child in d.element.body.iterchildren():
        if len(b.texts) >= MAX_BLOCKS:
            b.raw('<p class="note">… documento troncato nell\'anteprima</p>')
            break
        if child.tag == qn("w:p"):
            p = Paragraph(child, d)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name or "").lower() if p.style is not None else ""
            if style.startswith(("heading", "titolo", "title")):
                b.add("h4", _t(text), text)
            elif style.startswith(("list", "elenco")):
                b.add("p", "• " + _t(text), text, "li")
            else:
                b.add("p", _t(text).replace("\n", "<br>"), text)
        elif child.tag == qn("w:tbl"):
            b.raw("<table>")
            for row in Table(child, d).rows:
                cells, seen = [], set()
                for c in row.cells:  # le celle unite si ripetono: una volta sola
                    if id(c._tc) in seen:
                        continue
                    seen.add(id(c._tc))
                    cells.append(c.text.strip())
                if any(cells):
                    b.add("tr", "".join(f"<td>{_t(c).replace(chr(10), '<br>')}</td>" for c in cells), " | ".join(cells))
            b.raw("</table>")


# --- Excel ------------------------------------------------------------------------------------

def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "vero" if v else "falso"
    if isinstance(v, float):
        if v.is_integer():
            return str(int(v))
        return f"{v:.6f}".rstrip("0").rstrip(".")
    if isinstance(v, dt.datetime):
        return v.strftime("%d/%m/%Y %H:%M") if (v.hour or v.minute) else v.strftime("%d/%m/%Y")
    if isinstance(v, dt.date):
        return v.strftime("%d/%m/%Y")
    return str(v).strip()


def _col(n: int) -> str:
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def _sheet_rows(data: bytes, ext: str, page: int) -> tuple[list[str], list[list[str]], bool]:
    """(nomi dei fogli, righe del foglio `page` come testo, troncato)."""
    rows: list[list[str]] = []
    cut = False
    if ext == ".xls":
        import xlrd

        wb = xlrd.open_workbook(file_contents=data, on_demand=True)
        try:
            names = wb.sheet_names()
            if not 1 <= page <= len(names):
                return names, [], False
            sh = wb.sheet_by_index(page - 1)
            cut = sh.nrows > MAX_ROWS
            for r in range(min(sh.nrows, MAX_ROWS)):
                vals = []
                for c in range(min(sh.ncols, MAX_COLS)):
                    cell = sh.cell(r, c)
                    v = cell.value
                    if cell.ctype == xlrd.XL_CELL_DATE:
                        try:
                            v = xlrd.xldate.xldate_as_datetime(v, wb.datemode)
                        except Exception:  # noqa: BLE001
                            pass
                    elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
                        v = bool(v)
                    elif cell.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK):
                        v = None
                    vals.append(_cell(v))
                rows.append(vals)
        finally:
            wb.release_resources()
        return names, rows, cut
    import openpyxl

    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        names = [ws.title for ws in wb.worksheets]
        if not 1 <= page <= len(names):
            return names, [], False
        for r, row in enumerate(wb.worksheets[page - 1].iter_rows(values_only=True)):
            if r >= MAX_ROWS:
                cut = True
                break
            rows.append([_cell(v) for v in row[:MAX_COLS]])
    finally:
        wb.close()
    return names, rows, cut


def _excel(data: bytes, ext: str, page: int, b: Blocks) -> list[str]:
    names, rows, cut = _sheet_rows(data, ext, page)
    while rows and not any(rows[-1]):
        rows.pop()
    width = max((max((i + 1 for i, v in enumerate(r) if v), default=0) for r in rows), default=0)
    b.raw('<table class="grid"><thead><tr><th></th>' + "".join(f"<th>{_col(c + 1)}</th>" for c in range(width))
          + "</tr></thead><tbody>")
    for r, row in enumerate(rows):
        vals = (row + [""] * width)[:width]
        if not any(vals):
            b.raw(f'<tr class="empty"><th>{r + 1}</th>' + "<td></td>" * width + "</tr>")
            continue
        cells = "".join(f'<td{" class=num" if v and v.replace(".", "").replace("-", "").isdigit() else ""}>{_t(v)}</td>'
                        for v in vals)
        b.add("tr", f"<th>{r + 1}</th>{cells}", " | ".join(v for v in vals if v))
    b.raw("</tbody></table>")
    if cut:
        b.raw(f'<p class="note">Anteprima limitata alle prime {MAX_ROWS} righe del foglio.</p>')
    if not rows:
        b.raw('<p class="note">Foglio vuoto.</p>')
    return names


# --- mail -------------------------------------------------------------------------------------

def _mail(data: bytes, ext: str, b: Blocks) -> list[str]:
    from .extract.text import html_to_text

    if ext == ".msg":
        import extract_msg

        msg = extract_msg.openMsg(data)
        try:
            body = (msg.body or "").strip()
            if not body and getattr(msg, "htmlBody", None):
                raw = msg.htmlBody
                body = html_to_text(raw.decode("utf-8", "ignore") if isinstance(raw, bytes) else str(raw))
            head = [("Da", msg.sender), ("A", msg.to), ("Cc", msg.cc), ("Data", msg.date), ("Oggetto", msg.subject)]
            names = [a.longFilename or a.shortFilename or "allegato" for a in msg.attachments]
        finally:
            msg.close()
    else:
        import email
        from email import policy

        m = email.message_from_bytes(data, policy=policy.default)
        part = m.get_body(preferencelist=("plain", "html"))
        body = ""
        if part is not None:
            content = part.get_content()
            body = html_to_text(content) if part.get_content_type() == "text/html" else str(content)
        head = [(k, m.get(h, "")) for k, h in (("Da", "From"), ("A", "To"), ("Cc", "Cc"), ("Data", "Date"), ("Oggetto", "Subject"))]
        names = [p.get_filename() or "allegato" for p in m.iter_attachments()]
    b.raw('<table class="mailhead">')
    for k, v in head:
        v = v.strftime("%d/%m/%Y %H:%M") if isinstance(v, dt.datetime) else str(v or "").strip()
        if v:
            b.add("tr", f"<th>{k}</th><td>{_t(v)}</td>", v)
    b.raw("</table>")
    # paragrafi separati da righe vuote; le righe citate ("> …") restano com'erano
    para: list[str] = []
    for line in (body.replace("\r", "") + "\n\n").split("\n"):
        if line.strip():
            para.append(line.rstrip())
            continue
        if para:
            text = "\n".join(para)
            b.add("p", _t(text).replace("\n", "<br>"), text)
            para = []
        if len(b.texts) >= MAX_BLOCKS:
            break
    return names


# --- ingresso ---------------------------------------------------------------------------------

def _convert(data: bytes, ext: str) -> tuple[bytes, str]:
    """.doc/.rtf/.odt → .docx e .ods → .xlsx con LibreOffice, come in indicizzazione."""
    from .extract.legacy import _TARGET, convert_with_soffice

    target = _TARGET[ext]
    work = Path(tempfile.mkdtemp(prefix="indexer_prev_"))
    try:
        src = work / ("in" + ext)
        src.write_bytes(data)
        out = convert_with_soffice(src, target)
        try:
            return out.read_bytes(), "." + target
        finally:
            shutil.rmtree(out.parent, ignore_errors=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build(data: bytes, ext: str, page: int = 1) -> dict:
    """{kind: word|excel|mail, html, texts, sheets?, attachments?}."""
    ext = ext.lower()
    if ext in {".doc", ".rtf", ".odt", ".ods"}:
        data, ext = _convert(data, ext)
    b = Blocks()
    out: dict = {}
    if ext in WORD:
        out["kind"] = "word"
        _word(data, b)
    elif ext in EXCEL:
        out["kind"] = "excel"
        out["sheets"] = _excel(data, ext, page, b)
    elif ext in MAIL:
        out["kind"] = "mail"
        out["attachments"] = _mail(data, ext, b)
    else:
        raise ValueError(f"anteprima non disponibile per {ext}")
    out["html"] = "".join(b.html)
    out["texts"] = b.texts
    return out


def best_blocks(texts: list[str], quote: str = "", context: str = "") -> tuple[list[int], str]:
    """Blocchi da segnare: quello che contiene di più la frase copiata (almeno il 60% del suo peso), o una frase che la
    risposta riporta tra virgolette, o quello che ha più in comune con la frase della risposta, solo con prove forti
    (locate.context_ok)."""
    keys = [set(_tokens(t)) for t in texts]
    prove = [(_tokens(f), "quote") for f in [quote] + frammenti(context)] + [(_tokens(context), "context")]
    for words, how in prove:
        if not words:
            continue
        want = set(words)
        total = sum(_weight(k) for k in want)
        scores = [sum(_weight(k) for k in want & ks) for ks in keys]
        if not scores:
            break
        best = max(range(len(scores)), key=lambda n: scores[n])
        ok = scores[best] >= 0.6 * total if how == "quote" else context_ok(scores[best], len(want & keys[best]), total)
        if ok and scores[best] > 0:
            return [best], how
    return [], ""
