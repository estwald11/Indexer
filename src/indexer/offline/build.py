"""Build (or update) the index file of a data folder.

The ingestion path of archivio-core, without PostgreSQL: walk the folder, read only what is new or changed, index
identical copies once, extract (with OCR where a page has no text), segment, write. Incremental by construction: a
second run on the same folder compares size and modification time, re-reads only what changed, removes what
disappeared, and re-segments from the stored pages (no new OCR) when only the chunking changed.

Phases, so that expensive work is never wasted:
  1. inventory  walk the folder, diff against the index (new / changed / unchanged / removed)
  2. hashing    SHA-256 of the files to read, in parallel threads (I/O bound)
  3. dedup      a file whose content is already indexed becomes a ``duplicate`` row: no extraction, no OCR
  4. extract    a process pool extracts and segments; the main process writes in order and commits often, so an
                interrupted build resumes where it stopped
  5. AI        optional (arricchisci.py): the resolver's readings and the document summaries, with Claude
  6. vectors    optional: embed the chunks that have no vector yet (after the AI phase: readings change the surface)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from . import store
from .catalog import classify, document_date, is_hidden_or_temp, no_text_reason
from .chunking import chunk_documento, chunk_rows, impronta_frammenti
from .extract import READER_VERSION, ChildFile, UnsupportedFormat, extract_file
from .lexis import guess_language, stems_text
from .settings import Settings, get_settings, set_settings

log = logging.getLogger("indexer.offline.build")

MAX_CHILD_BYTES = 200 * 1024 * 1024
COMMIT_EVERY = 25


@dataclass
class BuildStats:
    files_seen: int = 0
    unchanged: int = 0
    new: int = 0
    changed: int = 0
    retried: int = 0
    removed: int = 0
    rechunked: int = 0
    duplicates: int = 0
    extracted: int = 0
    catalog: int = 0
    empty: int = 0
    errors: int = 0
    children: int = 0
    chunks: int = 0
    vectors: int = 0
    ai: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    waiting: dict[str, int] = field(default_factory=dict)   # documents without text, by the tool they wait for

    def as_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["warnings"] = self.warnings[:50]
        return d


def long_path(p: Path | str) -> str:
    """Windows paths beyond 260 characters are common in project archives: use the extended form."""
    s = str(p)
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        s = os.path.abspath(s)
        return "\\\\?\\UNC\\" + s[2:] if s.startswith("\\\\") else "\\\\?\\" + s
    return s


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).replace(microsecond=0).isoformat()


# --- worker side: extraction and segmentation (runs in a child process) ---------------------------------------------

def _segment(rel: str, kind: str, ext: str, pages: list, s: Settings) -> tuple[list, str | None]:
    text = "\n".join(p.text for p in pages)
    lang = guess_language(text)
    chunks = chunk_documento(pages, s.chunk_chars, s.chunk_overlap, kind=kind, ext=ext)
    rows = chunk_rows(rel, chunks, s.context_mode)
    return [(o, ps, pe, h, surf, stems_text(surf, lang)) for o, ps, pe, h, surf in rows], lang


def _extract_one(path: str, rel: str, kind: str, s: Settings, depth: int = 0) -> dict[str, Any]:
    ext = PurePosixPath(rel.rpartition("!/")[2] or rel).suffix.lower()
    out: dict[str, Any] = {"rel": rel, "kind": kind, "ext": ext, "pages": [], "chunks": [], "children": [],
                           "meta": {"_lettore": READER_VERSION}, "title": None, "method": None, "warning": None,
                           "error": None, "lang": None}
    try:
        res = extract_file(Path(path), kind)
    except UnsupportedFormat as exc:
        # the reader recognised the file is not what it says, or a variant no reader knows: not retried every build
        # like an error, read again when the readers change (READER_VERSION)
        out.update(status="catalog", warning=str(exc)[:500])
        return out
    except Exception as exc:
        out["status"] = "error"
        out["error"] = f"{type(exc).__name__}: {exc}"[:500]
        return out
    kind = res.kind or kind  # what the file turned out to be (a signed PDF is a PDF, an unknown file a text...)
    meta = {k: v for k, v in res.meta.items() if isinstance(v, (str, int, float, list, bool))}
    meta["_lettore"] = READER_VERSION
    if res.needs:
        meta["_manca"] = res.needs  # read again by the first build that has it
    out.update(kind=kind, method=res.method, title=res.title, warning=res.warning or res.no_text, meta=meta)
    out["pages"] = [(p.page_no, p.text, p.ocr) for p in res.pages]
    if res.text_chars:
        out["chunks"], out["lang"] = _segment(rel, kind, ext, res.pages, s)
    out["status"] = "extracted" if out["chunks"] else "catalog" if res.no_text else "empty"
    if depth < s.max_children_depth:
        seen: set[str] = set()
        for child in res.children:
            out["children"].append(_extract_child(rel, child, s, seen, depth + 1))
    elif res.children:
        out["warning"] = "; ".join(x for x in (out["warning"], "contenuto annidato oltre il limite: solo il primo "
                                                f"livello ({len(res.children)} file)") if x)
    return out


def _temp_name(name: str, ext: str) -> str:
    """The real file name, made safe for the disk: readers use it (a 'fattura.xml.p7m' says what is inside)."""
    base = PurePosixPath(name.replace("\\", "/")).name
    safe = "".join(ch if ch.isalnum() or ch in " .-_()" else "_" for ch in base).strip(" .")
    if not safe or len(safe) > 120 or not safe.lower().endswith(ext or ""):
        safe = "child" + (ext or "")
    return safe


def _unique_child_name(name: str, seen: set[str]) -> str:
    """The name of an attachment or zip member, made unique within its parent.

    Two attachments of one mail (or two members of one zip) can share a name -- inline images of a forwarded thread,
    for example, are all 'image001.png' -- but the index keys every document by its path: the second becomes
    'image001 (2).png', the third 'image001 (3).png'."""
    if name not in seen:
        seen.add(name)
        return name
    suffix = PurePosixPath(name).suffix
    stem = name[: len(name) - len(suffix)] if suffix else name
    n = 2
    while f"{stem} ({n}){suffix}" in seen:
        n += 1
    unique = f"{stem} ({n}){suffix}"
    seen.add(unique)
    return unique


def _extract_child(parent_rel: str, child: ChildFile, s: Settings, seen: set[str] | None = None,
                   depth: int = 1) -> dict[str, Any]:
    name = child.name.replace("\\", "/")
    if seen is not None:
        name = _unique_child_name(name, seen)
    rel = f"{parent_rel}!/{name}"
    fc = classify(rel)
    base: dict[str, Any] = {"rel": rel, "kind": fc.kind, "ext": child.ext, "size": len(child.data or b""),
                            "sha": hashlib.sha256(child.data).hexdigest() if child.data else None}
    if not child.data or not fc.read_content:
        why = no_text_reason(child.ext or "") or "contenuto non disponibile (troppo grande, cifrato o illeggibile)"
        return base | {"status": "catalog", "pages": [], "chunks": [], "children": [], "warning": why,
                       "meta": {"_lettore": READER_VERSION}}
    work = tempfile.mkdtemp(prefix="indexer_child_")
    try:
        tmp = Path(work) / _temp_name(name, child.ext)
        tmp.write_bytes(child.data)
        return base | _extract_one(str(tmp), rel, fc.kind, s, depth=depth)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _worker_init(s: Settings) -> None:
    set_settings(s)
    logging.basicConfig(level=logging.WARNING)


def _worker(task: tuple[str, str, str, Settings]) -> dict[str, Any]:
    path, rel, kind, s = task
    return _extract_one(path, rel, kind, s)


# --- main side ------------------------------------------------------------------------------------------------------

def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _walk(root: Path, skip: set[str], exclude: frozenset[str] = frozenset()) -> list[tuple[str, str, int, float]]:
    """(absolute long path, rel posix path, size, mtime) of every indexable file under root.

    `exclude`: paths relative to root ('/'-separated, case-insensitive), files or whole folders, never indexed --
    for example the folders of the tool that keeps its own files next to the documents it indexes."""
    out: list[tuple[str, str, int, float]] = []
    base = long_path(root)
    escl = {e.strip("/").lower() for e in exclude if e.strip("/")}

    def escluso(full: str) -> bool:
        return bool(escl) and os.path.relpath(full, base).replace(os.sep, "/").lower() in escl

    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith((".", "~", "$")) and d != "__pycache__"
                             and not escluso(os.path.join(dirpath, d)))
        for name in sorted(filenames):
            if is_hidden_or_temp(name):
                continue
            full = os.path.join(dirpath, name)
            if os.path.normcase(full) in skip or escluso(full):
                continue
            try:
                st = os.stat(full)
            except OSError:
                continue
            rel = os.path.relpath(full, base).replace(os.sep, "/")
            out.append((full, rel, st.st_size, st.st_mtime))
    return out


class Builder:
    def __init__(self, root: str | Path, index_path: str | Path, settings: Settings | None = None,
                 progress: Callable[[str], None] | None = None, move: bool = False, ai_client: Any = None,
                 exclude: Sequence[str] = ()) -> None:
        self.move = move
        self.exclude = frozenset(exclude)
        self.ai_client = ai_client   # tests: a client with the SDK's shape instead of Claude
        self.root = Path(root).resolve()
        self.index_path = Path(index_path).resolve()
        self.s = settings or get_settings()
        set_settings(self.s)
        self.surface = impronta_frammenti(self.s)
        self.progress = progress or (lambda msg: print(msg, file=sys.stderr, flush=True))
        self.stats = BuildStats()

    # ------------------------------------------------------------------------------------------------------------
    def run(self) -> BuildStats:
        t0 = time.monotonic()
        if not self.root.is_dir():
            raise NotADirectoryError(f"cartella non trovata: {self.root}")
        conn = store.connect(self.index_path, write=True)
        try:
            self._build(conn)
            store.set_meta(conn, "updated_at", datetime.now(UTC).replace(microsecond=0).isoformat())
            self.stats.seconds = round(time.monotonic() - t0, 1)
            store.set_meta(conn, "last_build", self.stats.as_dict())
            store.set_meta(conn, "counts", counts(conn))
        finally:
            store.close_standalone(conn)
        return self.stats

    def _build(self, conn) -> None:
        from .extract import ocr

        s = self.s
        old_root = store.get_meta(conn, "root")
        if old_root and os.path.normcase(old_root) != os.path.normcase(str(self.root)) and not self.move:
            raise ValueError(f"il file indice {self.index_path} appartiene alla cartella {old_root}: scegli un altro "
                             "file indice, oppure usa --sposta se la cartella e' stata spostata qui")
        store.set_meta(conn, "root", str(self.root))
        if store.get_meta(conn, "created_at") is None:
            store.set_meta(conn, "created_at", datetime.now(UTC).replace(microsecond=0).isoformat())
        store.set_meta(conn, "settings", {"chunk_chars": s.chunk_chars, "chunk_overlap": s.chunk_overlap,
                                          "context_mode": s.context_mode, "surface": self.surface})
        ocr_langs = ocr.languages() if s.ocr else ""
        store.set_meta(conn, "ocr", {"tesseract": ocr.tesseract_cmd(), "languages": ocr_langs})
        if s.ocr and not ocr_langs:
            self.stats.warnings.append("Tesseract OCR non trovato: le pagine scansionate e le immagini restano senza testo")
        from .extract.legacy import find_soffice
        from .extract.tools import available

        if not find_soffice():
            store.set_meta(conn, "libreoffice", None)
        tools_now = available()
        store.set_meta(conn, "strumenti", tools_now)

        # 1. inventory ------------------------------------------------------------------------------------------
        self.progress(f"Inventario di {self.root} ...")
        skip = {os.path.normcase(long_path(self.index_path)),
                os.path.normcase(long_path(str(self.index_path) + "-wal")),
                os.path.normcase(long_path(str(self.index_path) + "-shm")),
                os.path.normcase(long_path(str(self.index_path) + "-journal"))}
        files = _walk(self.root, skip, self.exclude)
        store.set_meta(conn, "exclude", sorted(self.exclude))
        self.stats.files_seen = len(files)
        known = {r["rel_path"]: r for r in conn.execute(
            "SELECT id, rel_path, size_bytes, mtime, status, surface, meta_json FROM documents WHERE parent_id IS NULL")}
        seen: set[str] = set()
        todo: list[tuple[str, str, int, float, int | None]] = []
        rechunk: list[int] = []
        for full, rel, size, mtime in files:
            seen.add(rel)
            old = known.get(rel)
            if old is not None and old["size_bytes"] == size and old["mtime"] == _iso(mtime) \
                    and old["status"] != "error" and not _read_again(old, tools_now):
                if old["status"] == "extracted" and old["surface"] != self.surface:
                    rechunk.append(old["id"])
                self.stats.unchanged += 1
                continue
            if old is None:
                self.stats.new += 1
            elif old["size_bytes"] == size and old["mtime"] == _iso(mtime):
                self.stats.retried += 1   # unchanged, but it failed last time or can be read better now
            else:
                self.stats.changed += 1
            todo.append((full, rel, size, mtime, old["id"] if old is not None else None))

        for rel, old in known.items():
            if rel not in seen:
                store.delete_document_tree(conn, old["id"])
                self.stats.removed += 1
        conn.commit()
        self.progress(f"{len(files)} file: {self.stats.new} nuovi, {self.stats.changed} modificati, "
                      f"{self.stats.unchanged} invariati, {self.stats.removed} rimossi"
                      + (f", {self.stats.retried} da rileggere (in errore, o ora leggibili)" if self.stats.retried
                         else ""))

        if rechunk:
            self.progress(f"Riframmentazione di {len(rechunk)} documenti (impostazioni cambiate, senza rileggere i file)")
            for doc_id in rechunk:
                self._rechunk(conn, doc_id)
            conn.commit()

        # 2-3. hashing and dedup ---------------------------------------------------------------------------------
        to_read: list[tuple[str, str, int, float, int | None, str | None]] = []
        catalog_only: list[tuple[str, str, int, float, int | None, str | None]] = []
        hashed: dict[str, str | None] = {}
        need_hash = [t for t in todo if t[2] <= s.max_file_mb * 1024 * 1024]
        if need_hash:
            self.progress(f"Impronte di {len(need_hash)} file ...")
            with ThreadPoolExecutor(max_workers=min(8, (os.cpu_count() or 4))) as pool:
                for t, h in zip(need_hash, pool.map(lambda t: _safe_sha(t[0]), need_hash)):
                    hashed[t[1]] = h
        for full, rel, size, mtime, old_id in todo:
            fc = classify(rel)
            sha = hashed.get(rel)
            item = (full, rel, size, mtime, old_id, sha)
            if not fc.read_content or size > s.max_file_mb * 1024 * 1024 or sha is None:
                catalog_only.append(item)
            else:
                to_read.append(item)

        for _full, rel, size, mtime, old_id, sha in catalog_only:
            fc = classify(rel)
            warn = None
            if size > s.max_file_mb * 1024 * 1024 and fc.read_content:
                warn = f"file oltre {s.max_file_mb} MB: solo catalogo"
            elif sha is None and fc.read_content:
                warn = "file non leggibile"
            ext = PurePosixPath(rel).suffix.lower()
            self._write(conn, {"rel": rel, "kind": fc.kind, "ext": ext,
                               "status": "catalog" if warn is None else "error", "error": warn, "pages": [],
                               "warning": no_text_reason(ext) if warn is None else None,
                               "chunks": [], "children": [], "meta": {"_lettore": READER_VERSION}},
                        size, mtime, sha, old_id, None)
        conn.commit()

        # 4. extraction in a process pool, written in completion order -------------------------------------------
        self._extract_batch(conn, to_read)

        # duplicates whose original went away (deleted, or changed into something else) take its place
        for _ in range(3):
            orphans = conn.execute(
                """SELECT d.id, d.rel_path, d.size_bytes, d.mtime, d.sha256 FROM documents d
                   WHERE d.status = 'duplicate' AND NOT EXISTS (SELECT 1 FROM documents o WHERE o.id = d.duplicate_of)
                """).fetchall()
            if not orphans:
                break
            again: list[tuple] = []
            for o in orphans:
                orig = conn.execute("SELECT id FROM documents WHERE sha256 = ? AND status IN ('extracted', 'empty') "
                                    "LIMIT 1", (o["sha256"],)).fetchone()
                if orig is not None:
                    conn.execute("UPDATE documents SET duplicate_of = ? WHERE id = ?", (orig[0], o["id"]))
                    continue
                top = o["rel_path"].split("!/")[0]
                row = conn.execute("SELECT id, size_bytes, mtime FROM documents WHERE rel_path = ?", (top,)).fetchone()
                full = long_path(self.root / top)
                if row is not None and os.path.exists(full):
                    mt = os.stat(full).st_mtime
                    again.append((full, top, row["size_bytes"], mt, row["id"], _safe_sha(full)))
            conn.commit()
            if not again:
                break
            self.progress(f"Rilettura di {len(again)} file che erano copie di documenti cambiati o rimossi")
            seen_top: set[str] = set()
            self._extract_batch(conn, [a for a in again if not (a[1] in seen_top or seen_top.add(a[1]))])

        self.stats.waiting = waiting_for_tools(conn)
        for tool, n in self.stats.waiting.items():
            from .extract.tools import missing_text

            self.stats.warnings.append(f"{n} file senza testo: {missing_text(tool)}")

        # 5. AI (optional) --------------------------------------------------------------------------------------
        if s.rimandi or s.sintesi:
            from . import arricchisci

            self.stats.ai = arricchisci.esegui(conn, s, rimandi=s.rimandi, sintesi_=s.sintesi, progress=self.progress,
                                               client=self.ai_client)

        # 6. vectors ---------------------------------------------------------------------------------------------
        self._vectors(conn)

    def _extract_batch(self, conn, to_read: list[tuple]) -> None:
        s = self.s
        originals = {r[0]: r[1] for r in conn.execute(
            "SELECT sha256, id FROM documents WHERE status IN ('extracted', 'empty') AND sha256 IS NOT NULL")}
        unique: list[tuple] = []
        pending_dupes: list[tuple] = []
        first_by_sha: dict[str, str] = {}
        for item in to_read:
            sha = item[5]
            if sha in originals and originals[sha] == item[4]:
                del originals[sha]  # read again in place: its old record is not an original to point to
            if sha in originals:
                self._write_duplicate(conn, item, originals[sha])
            elif sha in first_by_sha:
                pending_dupes.append(item)
            else:
                first_by_sha[sha] = item[1]
                unique.append(item)
        conn.commit()
        if not unique:
            return

        # small and fast files first, large PDFs (OCR) last: the index becomes useful early
        unique.sort(key=lambda t: ({"media": 2, "pdf": 1, "image": 1}.get(classify(t[1]).kind, 0), t[2]))
        workers = s.workers or max(1, (os.cpu_count() or 2) - 1)
        workers = min(workers, len(unique))
        self.progress(f"Lettura di {len(unique)} file con {workers} processi ...")
        by_rel = {t[1]: t for t in unique}
        done = 0
        last = time.monotonic()
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(s,)) as pool:
            futures = {}
            queue = iter(unique)
            for item in queue:
                futures[pool.submit(_worker, (item[0], item[1], classify(item[1]).kind, s))] = item[1]
                if len(futures) >= workers * 4:
                    break
            while futures:
                finished, _ = wait(futures, return_when=FIRST_COMPLETED)
                for fut in finished:
                    rel = futures.pop(fut)
                    _full, _rel, size, mtime, old_id, sha = by_rel[rel]
                    try:
                        result = fut.result()
                    except Exception as exc:
                        result = {"rel": rel, "kind": classify(rel).kind, "ext": PurePosixPath(rel).suffix.lower(),
                                  "status": "error", "error": f"{type(exc).__name__}: {exc}"[:500], "pages": [],
                                  "chunks": [], "children": [], "meta": {}}
                    self._write(conn, result, size, mtime, sha, old_id, None)
                    done += 1
                    if done % COMMIT_EVERY == 0:
                        conn.commit()
                    nxt = next(queue, None)
                    if nxt is not None:
                        futures[pool.submit(_worker, (nxt[0], nxt[1], classify(nxt[1]).kind, s))] = nxt[1]
                if time.monotonic() - last > 5:
                    last = time.monotonic()
                    self.progress(f"  {done}/{len(unique)} file letti, {self.stats.chunks} frammenti, "
                                  f"{self.stats.errors} errori")
        conn.commit()
        self.progress(f"  {done}/{len(unique)} file letti, {self.stats.chunks} frammenti, {self.stats.errors} errori")

        originals = {r[0]: r[1] for r in conn.execute(
            "SELECT sha256, id FROM documents WHERE status IN ('extracted', 'empty') AND sha256 IS NOT NULL")}
        for item in pending_dupes:
            if item[5] in originals:
                self._write_duplicate(conn, item, originals[item[5]])
            else:  # its original failed: read it on its own
                self._write(conn, _worker((item[0], item[1], classify(item[1]).kind, s)), item[2], item[3],
                            item[5], item[4], None)
        conn.commit()

    # ------------------------------------------------------------------------------------------------------------
    def _write_duplicate(self, conn, item: tuple, original_id: int) -> None:
        _full, rel, size, mtime, old_id, sha = item
        fc = classify(rel)
        self._write(conn, {"rel": rel, "kind": fc.kind, "ext": PurePosixPath(rel).suffix.lower(),
                           "status": "duplicate", "pages": [], "chunks": [], "children": [], "meta": {}},
                    size, mtime, sha, old_id, None, duplicate_of=original_id)

    def _write(self, conn, r: dict[str, Any], size: int, mtime: float, sha: str | None,
               old_id: int | None, parent_id: int | None, duplicate_of: int | None = None) -> int:
        rel = r["rel"]
        fc = classify(rel)
        if old_id is not None:
            store.delete_document_tree(conn, old_id)
        file_name = PurePosixPath(rel.rpartition("!/")[2] or rel).name
        mdt = datetime.fromtimestamp(mtime, tz=UTC)
        doc_date, date_src = document_date(file_name, r["kind"], r.get("meta") or {}, mdt)
        if parent_id is not None and date_src == "mtime":
            # an attachment is dated by the mail it came with, a zip member by the zip
            parent = conn.execute("SELECT doc_date FROM documents WHERE id = ?", (parent_id,)).fetchone()
            if parent is not None and parent[0]:
                doc_date, date_src = datetime.fromisoformat(parent[0]).date(), "parent"
        pages = r.get("pages") or []
        status = r["status"]
        cur = conn.execute(
            """INSERT INTO documents (rel_path, parent_id, file_name, ext, kind, collection, folder, size_bytes, mtime,
                   doc_date, doc_date_src, sha256, status, method, title, lang, pages, ocr_pages, duplicate_of,
                   warning, error, meta_json, surface, text_chars)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (rel, parent_id, file_name, r.get("ext"), r["kind"], fc.collection, fc.folder, size, _iso(mtime),
             doc_date.isoformat(), date_src, sha, status, r.get("method"), r.get("title"), r.get("lang"),
             len(pages) or None, sum(1 for p in pages if p[2]) or None, duplicate_of, r.get("warning"),
             r.get("error"), json.dumps(r.get("meta") or {}, ensure_ascii=False, default=str),
             self.surface if r.get("chunks") else None, sum(len(p[1] or "") for p in pages) if pages else None))
        doc_id = int(cur.lastrowid)
        if pages:
            conn.executemany("INSERT INTO pages (document_id, page_no, ocr, text_z) VALUES (?,?,?,?)",
                             [(doc_id, no, int(bool(ocr)), store.pack(text)) for no, text, ocr in pages])
        self._write_chunks(conn, doc_id, r.get("chunks") or [])
        key = {"extracted": "extracted", "catalog": "catalog", "empty": "empty", "error": "errors",
               "duplicate": "duplicates"}.get(status)
        if key:
            setattr(self.stats, key, getattr(self.stats, key) + 1)
        if status == "error" and len(self.stats.warnings) < 200:
            self.stats.warnings.append(f"{rel}: {r.get('error')}")
        for child in r.get("children") or []:
            self.stats.children += 1
            csha = child.get("sha")
            if csha and child.get("status") == "extracted":
                orig = conn.execute("SELECT id FROM documents WHERE sha256 = ? AND status = 'extracted' LIMIT 1",
                                    (csha,)).fetchone()
                if orig is not None:
                    child = {**child, "status": "duplicate", "pages": [], "chunks": []}
                    self._write(conn, child, child.get("size") or 0, mtime, csha, None, doc_id,
                                duplicate_of=int(orig[0]))
                    continue
            self._write(conn, child, child.get("size") or 0, mtime, csha, None, doc_id)
        return doc_id

    def _write_chunks(self, conn, doc_id: int, chunks: list) -> None:
        for o, ps, pe, heading, surf, stems in chunks:
            cur = conn.execute("INSERT INTO chunks (document_id, ord, page_start, page_end, heading) VALUES (?,?,?,?,?)",
                               (doc_id, o, ps, pe, heading))
            conn.execute("INSERT INTO chunks_fts (rowid, testo, radici) VALUES (?,?,?)", (cur.lastrowid, surf, stems))
        self.stats.chunks += len(chunks)

    def _rechunk(self, conn, doc_id: int) -> None:
        from .extract import PageText

        d = conn.execute("SELECT rel_path, kind, ext FROM documents WHERE id = ?", (doc_id,)).fetchone()
        pages = [PageText(r["page_no"], store.unpack(r["text_z"]), bool(r["ocr"])) for r in conn.execute(
            "SELECT page_no, ocr, text_z FROM pages WHERE document_id = ? ORDER BY page_no", (doc_id,))]
        chunk_ids = [r[0] for r in conn.execute("SELECT id FROM chunks WHERE document_id = ?", (doc_id,))]
        conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(c,) for c in chunk_ids])
        conn.executemany("DELETE FROM vectors WHERE chunk_id = ?", [(c,) for c in chunk_ids])
        conn.executemany("DELETE FROM letture WHERE chunk_id = ?", [(c,) for c in chunk_ids])
        conn.execute("DELETE FROM ai_stato WHERE document_id = ? AND fase = 'rimandi'", (doc_id,))  # new passages
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
        chunks, lang = _segment(d["rel_path"], d["kind"], d["ext"] or "", pages, self.s)
        self._write_chunks(conn, doc_id, chunks)
        conn.execute("UPDATE documents SET surface = ?, lang = ? WHERE id = ?", (self.surface, lang, doc_id))
        self.stats.rechunked += 1
        for child in conn.execute("SELECT id FROM documents WHERE parent_id = ? AND status = 'extracted'",
                                  (doc_id,)).fetchall():
            self._rechunk(conn, child[0])

    def _vectors(self, conn) -> None:
        self.s = fill_vectors(conn, self.s, self.progress, self.stats)


def fill_vectors(conn, s: Settings, progress: Callable[[str], None], stats: BuildStats) -> Settings:
    """Embed the chunks without a vector, if the build asks for vectors or the index already has them. Returns the
    settings it ran with (vectors turned on when the index had them)."""
    model = store.get_meta(conn, "vectors_model")
    if not s.vectors and not model:
        return s
    if not s.vectors:
        # the index already has vectors: new chunks get them too, or they would be invisible to that branch
        from dataclasses import replace

        s = replace(s, vectors=True, embed_model=model)
        set_settings(s)
    from . import embed

    if model and model != s.embed_model:
        progress(f"Modello dei vettori cambiato ({model} -> {s.embed_model}): ricalcolo di tutti i vettori")
        conn.execute("DELETE FROM vectors")
    progress(f"Vettori semantici con {s.embed_model} (al primo uso il modello viene scaricato) ...")
    try:
        emb = embed.get_embedder()
    except Exception as exc:
        stats.warnings.append(f"vettori non calcolati: {exc}")
        progress(f"  vettori non calcolati: {exc}")
        return s
    limit = s.embed_max_chunks_per_doc or 10**9
    todo = [r[0] for r in conn.execute(
        """SELECT c.id FROM chunks c LEFT JOIN vectors v ON v.chunk_id = c.id
           WHERE v.chunk_id IS NULL AND c.ord < ? ORDER BY c.document_id, c.ord""", (limit,))]
    dim = None
    last = time.monotonic()
    for i in range(0, len(todo), 256):
        ids = todo[i:i + 256]
        texts = [conn.execute("SELECT testo FROM chunks_fts WHERE rowid = ?", (c,)).fetchone()[0] for c in ids]
        vecs = emb.passages(texts)
        dim = vecs.shape[1]
        conn.executemany("INSERT OR REPLACE INTO vectors (chunk_id, vec) VALUES (?, ?)",
                         [(c, embed.to_blob(v)) for c, v in zip(ids, vecs)])
        conn.commit()
        stats.vectors += len(ids)
        if time.monotonic() - last > 5:
            last = time.monotonic()
            progress(f"  {stats.vectors}/{len(todo)} vettori")
    if dim is not None:
        store.set_meta(conn, "vectors_dim", int(dim))
    store.set_meta(conn, "vectors_model", s.embed_model)
    progress(f"  {stats.vectors}/{len(todo)} vettori")
    return s


def _read_again(old, tools_now: dict[str, bool]) -> bool:
    """An unchanged document is read again when it has no text (or only part of it) and that can now change: the
    program it waited for is there, or the readers learned formats since it was read."""
    if old["status"] not in ("catalog", "empty", "extracted"):
        return False
    try:
        meta = json.loads(old["meta_json"] or "{}")
    except ValueError:
        meta = {}
    manca = meta.get("_manca")
    if manca and tools_now.get(manca):
        return True
    return old["status"] != "extracted" and int(meta.get("_lettore") or 0) < READER_VERSION


def waiting_for_tools(conn) -> dict[str, int]:
    """Documents left without (all their) text, by the missing program or library that would read them."""
    out: dict[str, int] = {}
    for (manca, n) in conn.execute(
            "SELECT json_extract(meta_json, '$._manca') AS m, count(*) FROM documents "
            "WHERE json_extract(meta_json, '$._manca') IS NOT NULL GROUP BY m"):
        out[manca] = n
    return out


def _safe_sha(path: str) -> str | None:
    try:
        return _sha256(path)
    except OSError:
        return None


def counts(conn) -> dict[str, Any]:
    by_status = {r[0]: r[1] for r in conn.execute("SELECT status, count(*) FROM documents GROUP BY status")}
    by_kind = {r[0]: r[1] for r in conn.execute(
        "SELECT kind, count(*) FROM documents WHERE status = 'extracted' GROUP BY kind")}
    return {
        "documents": sum(by_status.values()),
        "by_status": by_status,
        "extracted_by_kind": by_kind,
        "chunks": conn.execute("SELECT count(*) FROM chunks").fetchone()[0],
        "vectors": conn.execute("SELECT count(*) FROM vectors").fetchone()[0],
        "pages": conn.execute("SELECT count(*) FROM pages").fetchone()[0],
        "collections": conn.execute("SELECT count(DISTINCT collection) FROM documents WHERE collection <> ''")
        .fetchone()[0],
    }


def build(root: str | Path, index_path: str | Path, settings: Settings | None = None,
          progress: Callable[[str], None] | None = None, move: bool = False, ai_client: Any = None,
          exclude: Sequence[str] = ()) -> BuildStats:
    return Builder(root, index_path, settings, progress, move, ai_client, exclude).run()
