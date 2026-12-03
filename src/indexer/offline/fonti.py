"""Sources of an answer: the cited passage, found again on the page and highlighted (the sources view of the MCP
server, ui/fonti.html).

The model cites [file, p. N] in its answer and, at the end, passes the same citations to `mostra_fonti` with the
document_id and a phrase copied verbatim from the page. `anteprima` gives the page as the user would see it, with the
passage marked -- the same criteria and code as Project Agent's preview (locate.py, preview.py):

    PDF (also scans, signed PDFs)    the page as an image, and boxes over the passage (the index's own words, OCR too)
    Word, Excel, mail                HTML built here, with the block of the passage marked
    images (scans as JPG/TIFF)       the image, and boxes over the passage if Tesseract reads it
    everything else                  the page text the index holds (drawings, models, transcripts, slides, text...)
                                     with the paragraph of the passage marked

The file is read from the indexed folder; an attachment or archive member ("mail.msg!/offerta.pdf") is taken out of
its parent again, a signed file (.p7m) is unwrapped. Nothing is written anywhere.
"""

from __future__ import annotations

import base64
import io
import logging
import re
import shutil
import tempfile
from html import escape
from pathlib import Path, PurePosixPath
from typing import Any

from . import store
from .catalog import IMAGE_EXT, PDF_EXT, SIGNED_EXT, classify
from .locate import Word, image_words, locate, page_words
from .preview import EXCEL, PREVIEW_EXTS, best_blocks, build

log = logging.getLogger("indexer.offline.fonti")

PDF_DPI = 110
MAX_SIDE_PX = 2000          # an A0 drawing at 110 dpi would be a 25-megapixel image in the conversation
MAX_FILE_MB = 80
MAX_TEXT_BLOCK_LINES = 12   # a page of text without blank lines (a drawing, a transcript): blocks of a few lines
MAX_FONTI = 40

_words_cache: dict[tuple, tuple[list[Word], bool]] = {}
_preview_cache: dict[tuple, dict] = {}
_bytes_cache: dict[tuple, tuple[bytes, str] | None] = {}


def _remember(cache: dict, key: tuple, value, limit: int):
    cache[key] = value
    while len(cache) > limit:
        cache.pop(next(iter(cache)))
    return value


# --- the file of a document ------------------------------------------------------------------------------------------

def _children(data: bytes, name: str) -> dict[str, bytes | None]:
    """The attachments or members of a file, by the name the index gave them (build._unique_child_name)."""
    from .build import _temp_name, _unique_child_name
    from .extract import extract_file

    ext = PurePosixPath(name).suffix.lower()
    work = tempfile.mkdtemp(prefix="indexer_fonte_")
    try:
        tmp = Path(work) / _temp_name(name, ext)
        tmp.write_bytes(data)
        res = extract_file(tmp, classify(name).kind)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    seen: set[str] = set()
    return {_unique_child_name(c.name.replace("\\", "/"), seen): c.data for c in res.children}


def _unsigned(data: bytes, name: str) -> tuple[bytes, str]:
    """A signed file (.p7m, .m7m, .tsd) as the document inside it, with its name."""
    from .extract.signed import signed_content

    work = tempfile.mkdtemp(prefix="indexer_fonte_")
    try:
        tmp = Path(work) / ("firmato" + PurePosixPath(name).suffix.lower())
        tmp.write_bytes(data)
        content, _, inner = signed_content(tmp)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return content, PurePosixPath(name).with_name(PurePosixPath(inner).name).name


def file_bytes(root: str | None, doc: dict) -> tuple[bytes, str] | None:
    """(content, name) of a document as the reader of its format wants it; None if the file is not there any more,
    is too big for a preview, or the attachment cannot be taken out again."""
    if not root:
        return None
    key = (doc["rel_path"], doc.get("sha256") or doc.get("mtime"))
    if key in _bytes_cache:
        return _bytes_cache[key]
    got: tuple[bytes, str] | None = None
    parts = doc["rel_path"].split("!/")
    path = Path(root) / parts[0]
    try:
        if path.is_file() and path.stat().st_size <= MAX_FILE_MB * 1024 * 1024:
            data: bytes | None = path.read_bytes()
            name = PurePosixPath(parts[0]).name
            for child in parts[1:]:
                data = _children(data, name).get(child) if data is not None else None
                name = child
            if data is not None:
                if PurePosixPath(name).suffix.lower() in SIGNED_EXT:
                    data, name = _unsigned(data, name)
                got = (data, name)
    except Exception as exc:  # noqa: BLE001
        log.warning("file di %s non leggibile per l'anteprima: %s", doc["rel_path"], exc)
    small = got is None or len(got[0]) <= 20 * 1024 * 1024
    return _remember(_bytes_cache, key, got, 6) if small else got


# --- previews --------------------------------------------------------------------------------------------------------

def _jpeg_uri(img) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=80, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _pdf(doc: dict, data: bytes, pagina: int, frase: str, contesto: str) -> dict:
    import pymupdf
    from PIL import Image

    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        n = pdf.page_count
        pno = max(1, min(pagina, n))
        page = pdf[pno - 1]
        side_pt = max(page.rect.width, page.rect.height) or 1
        dpi = max(30, min(PDF_DPI, int(MAX_SIDE_PX * 72 / side_pt)))
        img = Image.open(io.BytesIO(page.get_pixmap(dpi=dpi).tobytes("png")))
        # the words of a scanned page cost an OCR (a few seconds): they stay for the next citations
        ck = (doc["id"], pno, str(doc.get("mtime")))
        words, ocr = _words_cache.get(ck) or _remember(_words_cache, ck, page_words(page), 64)
    rects, how = locate(words, frase, contesto) if (frase or contesto) else ([], "")
    return {"tipo": "pdf", "pagina": pno, "pagine": n, "immagine": _jpeg_uri(img),
            "riquadri": [[round(v, 4) for v in r] for r in rects], "come": how, "ocr": ocr}


def _office(doc: dict, data: bytes, ext: str, pagina: int, frase: str, contesto: str) -> dict:
    fogli = ext in EXCEL or ext == ".ods"
    ck = (doc["id"], str(doc.get("mtime")), pagina if fogli else 1)
    pv = _preview_cache.get(ck) or _remember(_preview_cache, ck, build(data, ext, pagina), 24)
    hl, how = best_blocks(pv["texts"], frase, contesto)
    return {"tipo": pv["kind"], "pagina": pagina, "pagine": len(pv.get("sheets") or []) or 1, "html": pv["html"],
            "segnati": hl, "come": how, "fogli": pv.get("sheets") or [], "allegati": pv.get("attachments") or []}


def _immagine(doc: dict, data: bytes, ext: str, pagina: int, frase: str, contesto: str) -> dict:
    from PIL import Image, ImageSequence

    if ext in (".heic", ".heif", ".avif"):
        from .extract.image import _register_heif

        _register_heif()
    with Image.open(io.BytesIO(data)) as im:
        frames = getattr(im, "n_frames", 1) or 1
        pno = max(1, min(pagina, frames))
        frame = next(f for n, f in enumerate(ImageSequence.Iterator(im)) if n == pno - 1).copy()
    rects, how = [], ""
    if frase or contesto:
        ck = (doc["id"], pno, str(doc.get("mtime")))
        words = _words_cache.get(ck)
        if words is None:
            words = _remember(_words_cache, ck, (image_words(frame), True), 64)
        rects, how = locate(words[0], frase, contesto)
    if max(frame.size) > MAX_SIDE_PX:
        frame.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX))
    return {"tipo": "immagine", "pagina": pno, "pagine": frames, "immagine": _jpeg_uri(frame),
            "riquadri": [[round(v, 4) for v in r] for r in rects], "come": how}


_HEADING = re.compile(r"^#{1,6}\s+")


def _text_blocks(text: str) -> list[str]:
    """Paragraphs of a page of text; a long run of lines without a blank one (a drawing's texts, a transcript, a
    sheet) in blocks of a few lines, so the mark falls on the passage and not on the whole page."""
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text.replace("\r", "")):
        run: list[str] = []
        for ln in [x.rstrip() for x in para.split("\n") if x.strip()]:
            if _HEADING.match(ln):  # a heading ("## Layout Tavola 01", "## Foglio: Computo") is a block of its own
                out += ["\n".join(run), ln] if run else [ln]
                run = []
                continue
            run.append(ln)
            if len(run) >= MAX_TEXT_BLOCK_LINES:
                out.append("\n".join(run))
                run = []
        if run:
            out.append("\n".join(run))
    return out


def _testo(conn, doc: dict, text_id: int, pagina: int, frase: str, contesto: str) -> dict | None:
    """The page text the index holds, as paragraphs, with the one of the passage marked."""
    rows = conn.execute("SELECT page_no, text_z FROM pages WHERE document_id = ? ORDER BY page_no",
                        (text_id,)).fetchall()
    if not rows:
        return None
    numbers = [r["page_no"] for r in rows]
    pno = pagina if pagina in numbers else min(numbers, key=lambda n: abs(n - pagina))
    text = store.unpack(next(r["text_z"] for r in rows if r["page_no"] == pno))
    blocks = _text_blocks(text)
    html = []
    for n, b in enumerate(blocks):
        if _HEADING.match(b) and "\n" not in b:
            html.append(f'<h4 data-b="{n}">{escape(_HEADING.sub("", b))}</h4>')
        else:
            html.append(f'<p data-b="{n}">{escape(b).replace(chr(10), "<br>")}</p>')
    hl, how = best_blocks(blocks, frase, contesto)
    return {"tipo": "testo", "pagina": pno, "pagine": max(numbers), "html": "".join(html) or
            '<p class="note">Pagina senza testo.</p>', "segnati": hl, "come": how}


def anteprima(conn, root: str | None, document_id: int, pagina: int | None, frase: str = "",
              contesto: str = "") -> dict | None:
    """The cited page with the passage marked, for the sources view; None if the document is not in the index."""
    d = conn.execute("SELECT * FROM documents WHERE id = ?", (int(document_id),)).fetchone()
    if d is None:
        return None
    doc = dict(d)
    pagina = max(1, int(pagina or 1))
    frase, contesto = (frase or "")[:400], (contesto or "")[:600]
    text_id = doc["duplicate_of"] if doc["status"] == "duplicate" and doc["duplicate_of"] else doc["id"]
    kind = doc.get("kind") or ""
    out: dict | None = None
    try:
        got = file_bytes(root, doc)
        if got is not None:
            data, name = got
            ext = PurePosixPath(name).suffix.lower()
            if ext in PDF_EXT or (kind == "pdf" and ext not in PREVIEW_EXTS):
                out = _pdf(doc, data, pagina, frase, contesto)
            elif ext in PREVIEW_EXTS:
                out = _office(doc, data, ext, pagina, frase, contesto)
            elif ext in IMAGE_EXT or kind == "image":
                out = _immagine(doc, data, ext, pagina, frase, contesto)
    except Exception as exc:  # noqa: BLE001
        # a Word file python-docx refuses, a .doc without LibreOffice...: the text of the index says the same
        log.warning("anteprima di %s non riuscita: %s", doc["rel_path"], exc)
        out = None
    if out is None:
        out = _testo(conn, doc, text_id, pagina, frase, contesto)
    if out is None:
        why = doc.get("warning") or doc.get("error") or "il documento non ha testo nell'indice"
        out = {"tipo": "nessuna", "messaggio": f"Nessuna anteprima: {why}"}
    return out | {"document_id": doc["id"], "file_name": doc["file_name"], "percorso": doc["rel_path"],
                  "frase": frase}


# --- the data of the view --------------------------------------------------------------------------------------------

def _name_key(name: str) -> str:
    """A file name reduced to lower-case letters and digits: the same name cited with other spaces or signs."""
    return "".join(ch for ch in (name or "").lower() if ch.isalnum())


def _cited_name(file: str) -> str:
    """The bare file name of a citation: "[Verbale 12.pdf, p. 2]", "cartella/Verbale 12.pdf" -> "Verbale 12.pdf"."""
    base = (file or "").strip().strip("[]\"'«»").strip()
    base = re.sub(r",\s*(p|pp|pag|pagg|pagina|pagine|foglio)\.?\s*[\d\-–, ]+$", "", base, flags=re.I).strip()
    return base.replace("\\", "/").rpartition("!/")[2].rpartition("/")[2]


def risolvi(conn, document_id: Any, file: str = "", pagina: int = 1) -> tuple[int | None, bool]:
    """(the document a citation means, whether it was found by name). The id is trusted when its file has the
    cited name (or no name is given); otherwise -- an id from another index, a slip of the model -- the document is
    found by its name: the one that has the cited page, an extracted one, the latest. A name found nowhere leaves
    the id as it is."""
    try:
        did: int | None = int(document_id) if document_id is not None and str(document_id).strip() else None
    except (TypeError, ValueError):
        did = None
    d = conn.execute("SELECT id, file_name FROM documents WHERE id = ?", (did,)).fetchone() if did else None
    name = _cited_name(file)
    key = _name_key(name)
    if not key or (d is not None and key in (_name_key(d["file_name"]), _name_key(PurePosixPath(d["file_name"]).stem))):
        return (d["id"] if d is not None else None), False
    rows = conn.execute("SELECT id, file_name, pages, status FROM documents WHERE lower(file_name) = lower(?)",
                        (name,)).fetchall()
    if not rows:
        rows = [r for r in conn.execute("SELECT id, file_name, pages, status FROM documents")
                if key in (_name_key(r["file_name"]), _name_key(PurePosixPath(r["file_name"]).stem))]
    if not rows:
        return (d["id"] if d is not None else None), False
    best = max(rows, key=lambda r: ((r["pages"] or 0) >= pagina, r["status"] == "extracted", r["id"]))
    return best["id"], True


def citazioni(conn, fonti: list[Any]) -> list[dict]:
    """The citations as plain dicts, each with the document it means (risolvi) and `corretto` if found by name."""
    out = []
    for raw in fonti[:MAX_FONTI]:
        f = raw.model_dump() if hasattr(raw, "model_dump") else dict(raw)
        pagina = max(1, int(f.get("pagina") or 1))
        did, corretto = risolvi(conn, f.get("document_id"), f.get("file") or "", pagina)
        out.append({"document_id": did, "id_dato": f.get("document_id"), "corretto": corretto, "pagina": pagina,
                    "file": f.get("file") or "", "frase": (f.get("frase") or "").strip(),
                    "contesto": (f.get("contesto") or "").strip()})
    return out


def dati_vista(conn, fonti: list[Any]) -> dict:
    """The citations grouped by document, numbered in the order of the first citation, each with its pages and the
    phrase to highlight."""
    docs: dict[Any, dict] = {}
    corretti = []
    for f in citazioni(conn, fonti):
        did = f["document_id"]
        if did is None:
            did = f"? {f['file'] or f['id_dato']}"
        if f["corretto"]:
            corretti.append(f)
        if did not in docs:
            d = conn.execute("SELECT id, rel_path, file_name, kind, pages, collection, status FROM documents "
                             "WHERE id = ?", (f["document_id"],)).fetchone() if f["document_id"] else None
            docs[did] = {"n": len(docs) + 1, "document_id": f["document_id"] or f["id_dato"],
                         "accessibile": d is not None, "passaggi": []}
            if d is None and f["file"]:
                docs[did]["file_name"] = _cited_name(f["file"])
            if d is not None:
                contenitore, dentro, _ = d["rel_path"].rpartition("!/")
                # an attachment or archive member says where it is ("in offerta.eml"); a file, its folder
                cartella = f"in {contenitore}" if dentro else d["rel_path"].rpartition("/")[0]
                docs[did].update(file_name=d["file_name"], percorso=d["rel_path"], cartella=cartella,
                                 pagine_totali=d["pages"], tipo=d["kind"])
        pagina, frase = f["pagina"], f["frase"]
        if not any(p["pagina"] == pagina and p["frase"] == frase for p in docs[did]["passaggi"]):
            docs[did]["passaggi"].append({"pagina": pagina, "frase": frase, "contesto": f["contesto"]})
    return {"fonti": list(docs.values()), "corretti": [
        {"id_dato": c["id_dato"], "file": c["file"], "document_id": c["document_id"]} for c in corretti]}


def note_corretti(d: dict) -> str:
    """For the model: the ids that were not the cited file's, so it does not reuse them."""
    if not d.get("corretti"):
        return ""
    righe = [f"- {c['file']}: document_id {c['id_dato']} non è questo file in questo indice; è il {c['document_id']}"
             for c in d["corretti"]]
    return ("\nCorretti dal nome del file (usa i document_id dei risultati di `cerca` e `leggi_documento` di questo "
            "stesso server: gli id di altri server o archivi sono diversi):\n" + "\n".join(righe))


def riepilogo(d: dict) -> str:
    righe = []
    for doc in d["fonti"]:
        if not doc["accessibile"]:
            righe.append(f"{doc['n']}. documento {doc['document_id']}: non è in questo indice")
            continue
        pagine = ", ".join(f"p. {p['pagina']}" for p in doc["passaggi"])
        righe.append(f"{doc['n']}. {doc['percorso']} ({pagine})")
    return (f"Fonti mostrate all'utente sotto la risposta ({len(d['fonti'])} documenti; al clic su una pagina vede "
            "il passaggio evidenziato):\n" + "\n".join(righe) + note_corretti(d))
