"""The index file: one SQLite database that holds everything an agent needs to answer from a data folder.

    meta        root folder, build settings, dates, counts
    documents   one row per file (and per mail attachment / zip member): path, kind, size, dates, pages, status
    pages       the extracted text of every page (zlib-compressed): what the agent reads to verify and cite
    chunks      the retrieval units: document, page range, section heading
    chunks_fts  FTS5 over the chunk surface (``testo``: words as written; ``radici``: stems), rowid = chunk id
    vectors     optional float16 embeddings of the same surface, rowid = chunk id

Written only when the AI phase is asked for (risolutore.py, sintesi.py):
    letture            per chunk, the resolver's readings (verified) and the rejected ones, with their sources
    sintesi_documenti  per document, the record card: summary, type, date, facts each with its quote and page
    ai_stato           per document and phase, the fingerprint of the settings it was done with
    ai_cache           every model answer by request hash: an interrupted run resumes without paying twice

One file, so it can be copied, mailed, versioned or pointed at. While a build runs SQLite keeps a WAL beside it; at
the end of the build it is folded back in and the file stands alone.
"""

from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path
from typing import Any

FORMAT_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS documents (
    id            INTEGER PRIMARY KEY,
    rel_path      TEXT NOT NULL UNIQUE,      -- '/'-separated, relative to the root; children: 'mail.msg!/att.pdf'
    parent_id     INTEGER,
    file_name     TEXT NOT NULL,
    ext           TEXT,
    kind          TEXT,                      -- catalog.KINDS: pdf | image | office | mail | text | archive | cad | media | signed | other
    collection    TEXT,                      -- first folder level
    folder        TEXT,
    size_bytes    INTEGER,
    mtime         TEXT,                      -- ISO timestamp of the file on disk
    doc_date      TEXT,                      -- ISO date the document carries (see catalog.document_date)
    doc_date_src  TEXT,
    sha256        TEXT,
    status        TEXT NOT NULL,             -- extracted | catalog | empty | duplicate | error
    method        TEXT,
    title         TEXT,
    lang          TEXT,
    pages         INTEGER,
    text_chars    INTEGER,                   -- characters of extracted text (the summaries skip short documents)
    ocr_pages     INTEGER,
    duplicate_of  INTEGER,
    warning       TEXT,
    error         TEXT,
    meta_json     TEXT,
    surface       TEXT                       -- chunking fingerprint the chunks were written with
);
CREATE INDEX IF NOT EXISTS documents_sha ON documents(sha256);
CREATE INDEX IF NOT EXISTS documents_parent ON documents(parent_id);
CREATE INDEX IF NOT EXISTS documents_date ON documents(doc_date);
CREATE INDEX IF NOT EXISTS documents_collection ON documents(collection);

CREATE TABLE IF NOT EXISTS pages (
    document_id INTEGER NOT NULL,
    page_no     INTEGER NOT NULL,
    ocr         INTEGER NOT NULL DEFAULT 0,
    text_z      BLOB,
    PRIMARY KEY (document_id, page_no)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL,
    ord         INTEGER NOT NULL,
    page_start  INTEGER,
    page_end    INTEGER,
    heading     TEXT
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(document_id, ord);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    testo, radici, tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS vectors (chunk_id INTEGER PRIMARY KEY, vec BLOB NOT NULL);

CREATE TABLE IF NOT EXISTS letture (chunk_id INTEGER PRIMARY KEY, dati TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS sintesi_documenti (
    document_id INTEGER PRIMARY KEY,
    impronta    TEXT NOT NULL,
    doc_sha     TEXT,
    sintesi     TEXT,
    tipo        TEXT,
    data        TEXT,
    fatti       TEXT NOT NULL DEFAULT '{}',
    respinti    TEXT NOT NULL DEFAULT '[]',
    modello     TEXT,
    creata      TEXT
);

CREATE TABLE IF NOT EXISTS ai_stato (
    document_id INTEGER NOT NULL,
    fase        TEXT NOT NULL,               -- rimandi | sintesi
    impronta    TEXT NOT NULL,
    PRIMARY KEY (document_id, fase)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS ai_cache (
    chiave    TEXT PRIMARY KEY,
    risposta  TEXT NOT NULL,
    modello   TEXT,
    costo_usd REAL,
    creata    TEXT
);
"""


def connect(path: str | Path, *, write: bool = False) -> sqlite3.Connection:
    path = Path(path)
    if not write and not path.exists():
        raise FileNotFoundError(f"file indice non trovato: {path}")
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), check_same_thread=False)
    else:
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    if write:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(SCHEMA)
        _migrate(conn)
        if get_meta(conn, "format_version") is None:
            set_meta(conn, "format_version", FORMAT_VERSION)
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-65536")
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Columns added after format 1: an index file built before gets them on its next update."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(documents)")}
    if "text_chars" not in cols:
        conn.execute("ALTER TABLE documents ADD COLUMN text_chars INTEGER")


def has_table(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone() is not None


def close_standalone(conn: sqlite3.Connection) -> None:
    """Fold the WAL back into the file and leave a single self-contained database."""
    conn.commit()
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.close()


def get_meta(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def set_meta(conn: sqlite3.Connection, key: str, value: Any) -> None:
    conn.execute("INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                 (key, json.dumps(value, ensure_ascii=False, default=str)))


def pack(text: str) -> bytes:
    return zlib.compress(text.encode("utf-8"), 6)


def unpack(blob: bytes | None) -> str:
    return zlib.decompress(blob).decode("utf-8") if blob else ""


def delete_document_tree(conn: sqlite3.Connection, doc_id: int) -> int:
    """Remove a document, its children (attachments, zip members) and everything derived from them."""
    ids = [doc_id] + [r[0] for r in conn.execute(
        "WITH RECURSIVE t(id) AS (SELECT id FROM documents WHERE parent_id = ? "
        "UNION ALL SELECT d.id FROM documents d JOIN t ON d.parent_id = t.id) SELECT id FROM t", (doc_id,))]
    for i in ids:
        clear_content(conn, i)
        conn.execute("DELETE FROM documents WHERE id = ?", (i,))
    return len(ids)


def clear_content(conn: sqlite3.Connection, doc_id: int) -> None:
    chunk_ids = [r[0] for r in conn.execute("SELECT id FROM chunks WHERE document_id = ?", (doc_id,))]
    if chunk_ids:
        conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(c,) for c in chunk_ids])
        conn.executemany("DELETE FROM vectors WHERE chunk_id = ?", [(c,) for c in chunk_ids])
        conn.executemany("DELETE FROM letture WHERE chunk_id = ?", [(c,) for c in chunk_ids])
    conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
    conn.execute("DELETE FROM pages WHERE document_id = ?", (doc_id,))
    conn.execute("DELETE FROM sintesi_documenti WHERE document_id = ?", (doc_id,))
    conn.execute("DELETE FROM ai_stato WHERE document_id = ?", (doc_id,))
