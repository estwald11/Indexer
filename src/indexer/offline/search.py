"""Query an index file: what an agent calls.

    cerca            hybrid search over the chunks (FTS5 words+stems, optional vectors, RRF fusion), routed
    trova_documenti  the structured path: lists, counts and groupings over the document metadata, never the text
    leggi            the full text of pages of a document: to verify, quote and cite
    sfoglia          the content of a folder
    stato            what the index holds and how it was built

The search mirrors archivio-core's ``hybrid_search``: all words required first, then the same words in OR when that
finds fewer than k; RRF (k=60) over the lexical and vector lists; a 15% bonus to chunks both lists found and 10% to
exact matches of codes; at most three chunks per document, so the sources vary. Every result carries the route that
produced it and a citation ``[file, p. N]`` the agent can copy.

When the index went through the AI phase (arricchisci.py) a chunk may carry the resolver's readings: they are on its
search surface, so a question finds "idem c.s. ma DN 65" by what it means, but the text returned is the document's
own, and the readings come apart (``letture``) with the texts they were read from. A document may carry its record
card (``scheda``): a summary and facts written by Claude, each fact with the sentence and page that state it.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import date
from pathlib import Path
from typing import Any

from . import route as _route
from . import store
from .chunking import senza_letture
from .lexis import code_tokens, fts_query, query_terms
from .settings import get_settings

_GROUPS = {
    "collection": "d.collection", "folder": "d.folder", "kind": "d.kind", "ext": "d.ext",
    "year": "substr(d.doc_date, 1, 4)", "month": "substr(d.doc_date, 1, 7)", "status": "d.status",
}
_SORTS = {
    "date": "d.doc_date DESC, d.rel_path", "date_asc": "d.doc_date ASC, d.rel_path", "name": "d.file_name",
    "path": "d.rel_path", "size": "d.size_bytes DESC", "pages": "d.pages DESC",
}


def _as_date(v: Any) -> str | None:
    if v is None or v == "":
        return None
    if isinstance(v, date):
        return v.isoformat()
    return date.fromisoformat(str(v)[:10]).isoformat()


def _pages_label(a: int | None, b: int | None) -> str | None:
    if not a:
        return None
    return f"{a}" if not b or b == a else f"{a}-{b}"


def _like(s: str) -> str:
    return "%" + s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def parse_pages(spec: str | int | list | None) -> list[int] | None:
    """'3', '1-4', '2,5,7-9' -> page numbers; None = all."""
    if spec is None or spec == "":
        return None
    if isinstance(spec, int):
        return [spec]
    if isinstance(spec, list):
        return [int(x) for x in spec]
    out: list[int] = []
    for part in str(spec).replace(" ", "").split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out[:200]


class Index:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.conn = store.connect(self.path)
        self.lock = threading.RLock()   # leggi() on a copy re-enters to read the original
        self._vecs: tuple[Any, Any] | None = None
        self.vectors_model = store.get_meta(self.conn, "vectors_model")
        self.vectors_dim = store.get_meta(self.conn, "vectors_dim")
        self.root = store.get_meta(self.conn, "root")
        self.has_letture = store.has_table(self.conn, "letture") and bool(
            self.conn.execute("SELECT 1 FROM letture LIMIT 1").fetchone())
        self.has_sintesi = store.has_table(self.conn, "sintesi_documenti") and bool(
            self.conn.execute("SELECT 1 FROM sintesi_documenti WHERE sintesi IS NOT NULL LIMIT 1").fetchone())

    def close(self) -> None:
        self.conn.close()

    # --- filters ------------------------------------------------------------------------------------------------
    def _where(self, f: dict[str, Any], params: list[Any]) -> str:
        where = ["d.status = 'extracted'"]
        if f.get("collection"):
            where.append("d.collection LIKE ? ESCAPE '\\'")
            params.append(_like(f["collection"]))
        if f.get("path_contains"):
            where.append("d.rel_path LIKE ? ESCAPE '\\'")
            params.append(_like(f["path_contains"]))
        kinds = [k for k in (f.get("kinds") or []) if k != "*"]
        if kinds:
            where.append(f"d.kind IN ({','.join('?' * len(kinds))})")
            params.extend(kinds)
        if f.get("ext"):
            exts = [e if e.startswith(".") else "." + e for e in ([f["ext"]] if isinstance(f["ext"], str) else f["ext"])]
            where.append(f"d.ext IN ({','.join('?' * len(exts))})")
            params.extend(e.lower() for e in exts)
        if f.get("date_from"):
            where.append("d.doc_date >= ?")
            params.append(_as_date(f["date_from"]))
        if f.get("date_to"):
            where.append("d.doc_date <= ?")
            params.append(_as_date(f["date_to"]))
        if f.get("document_ids"):
            ids = [int(x) for x in f["document_ids"]]
            where.append(f"(d.id IN ({','.join('?' * len(ids))}) OR d.parent_id IN ({','.join('?' * len(ids))}))")
            params.extend(ids + ids)
        return " AND ".join(where)

    # --- lexical branch -----------------------------------------------------------------------------------------
    def _lexical(self, question: str, where: str, params: list[Any], n: int, k: int) -> list[tuple[int, float]]:
        sql = (f"SELECT f.rowid AS id, bm25(chunks_fts, 1.0, 0.7) AS score FROM chunks_fts f "
               f"JOIN chunks c ON c.id = f.rowid JOIN documents d ON d.id = c.document_id "
               f"WHERE chunks_fts MATCH ? AND {where} ORDER BY score LIMIT ?")
        rows: list[tuple[int, float]] = []
        q_and = fts_query(question, "and")
        if not q_and:
            return rows
        try:
            rows = [(r[0], -r[1]) for r in self.conn.execute(sql, [q_and, *params, n])]
        except sqlite3.OperationalError:
            rows = []
        if len(rows) < k and len(query_terms(question)) >= 2:
            # all words required leaves a long question with nothing: same words in OR, AND results stay ahead
            seen = {r[0] for r in rows}
            try:
                more = [(r[0], -r[1]) for r in self.conn.execute(sql, [fts_query(question, "or"), *params, n])]
            except sqlite3.OperationalError:
                more = []
            rows += [r for r in more if r[0] not in seen]
        return rows

    # --- vector branch ------------------------------------------------------------------------------------------
    def _matrix(self):
        import numpy as np

        from .embed import from_blobs

        if self._vecs is None:
            rows = self.conn.execute("SELECT chunk_id, vec FROM vectors ORDER BY chunk_id").fetchall()
            ids = np.array([r[0] for r in rows], dtype=np.int64)
            self._vecs = (ids, from_blobs([r[1] for r in rows], int(self.vectors_dim or 0)))
        return self._vecs

    def _vector(self, question: str, where: str, params: list[Any], n: int,
                filtered: bool) -> list[tuple[int, float]]:
        if not self.vectors_model or not self.vectors_dim:
            return []
        import numpy as np

        from .embed import get_embedder

        ids, mat = self._matrix()
        if not len(ids):
            return []
        qv = get_embedder(self.vectors_model).query(question)
        scores = mat @ qv
        if filtered:
            allowed = np.array([r[0] for r in self.conn.execute(
                f"SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id WHERE {where}", params)],
                dtype=np.int64)
            mask = np.isin(ids, allowed)
            scores = np.where(mask, scores, -np.inf)
        top = np.argsort(-scores)[:n]
        return [(int(ids[i]), float(scores[i])) for i in top if np.isfinite(scores[i])]

    # --- public API ---------------------------------------------------------------------------------------------
    def cerca(self, domanda: str, *, k: int = 8, collection: str | None = None, kinds: list[str] | None = None,
              ext: str | list[str] | None = None, date_from: Any = None, date_to: Any = None,
              path_contains: str | None = None, document_ids: list[int] | None = None, instrada: bool = True,
              max_chars: int = 1200) -> dict[str, Any]:
        """Hybrid search. Returns the route taken and the chunks found, each with its citation."""
        s = get_settings()
        domanda = (domanda or "").strip()
        if not domanda:
            return {"errore": "domanda vuota"}
        explicit = {"collection": collection, "kinds": kinds, "date_from": date_from, "date_to": date_to}
        r = _route.decide(domanda, explicit=explicit, enabled=instrada)
        f = dict(r.filters)
        f.update({"ext": ext, "path_contains": path_contains, "document_ids": document_ids})
        out: dict[str, Any] = {"rotta": r.as_dict()}
        if r.metadata_only:
            docs = self.trova_documenti(**{k_: v for k_, v in f.items() if k_ in (
                "collection", "kinds", "ext", "date_from", "date_to", "path_contains")},
                sort="date", limit=max(k, 50))
            out["nota"] = ("la domanda chiede un elenco o un conteggio: la risposta viene dai metadati dei documenti "
                           "(trova_documenti), non dal testo")
            out["documenti"] = docs
            return out
        params: list[Any] = []
        with self.lock:
            where = self._where(f, params)
            n = max(s.candidates, k * 4)
            lex = self._lexical(domanda, where, params, n, k)
            vec = self._vector(domanda, where, params, n, filtered=len(params) > 0) if r.vectors else []
            hits = self._fuse(domanda, lex, vec)
            if r.by_date:
                dates = self._doc_dates([h["id"] for h in hits])
                hits.sort(key=lambda h: dates.get(h["id"], ""), reverse=True)
            out["risultati"] = self._materialize(hits, k, max_chars, s.per_doc_limit)
        out["rami"] = {"lessicale": len(lex), "vettoriale": len(vec) if r.vectors else "spento",
                       "vettori_nell_indice": bool(self.vectors_model)}
        if any("letture" in x for x in out["risultati"]):
            out["nota_letture"] = ("`letture`: frasi del frammento che rimandano ad altro testo (\"idem c.s.\", "
                                   "\"come da offerta\", una risposta), riscritte per intero da Claude durante "
                                   "l'indicizzazione e verificate sulle fonti indicate. Non sono il testo del documento: "
                                   "cita il testo e le fonti, e verifica con leggi_documento")
        if not out["risultati"]:
            out["nota"] = ("nessun frammento trovato: prova sinonimi o termini più generali, togli i filtri, "
                           "o usa trova_documenti per cercare per nome di file")
        return out

    def _fuse(self, question: str, lex: list[tuple[int, float]], vec: list[tuple[int, float]]) -> list[dict]:
        k = get_settings().rrf_k
        fused: dict[int, dict[str, Any]] = {}
        for rank, (cid, sc) in enumerate(lex):
            h = fused.setdefault(cid, {"id": cid, "score": 0.0, "signals": {}})
            h["score"] += 1.0 / (k + rank + 1)
            h["signals"]["lessicale"] = round(sc, 3)
        for rank, (cid, sc) in enumerate(vec):
            h = fused.setdefault(cid, {"id": cid, "score": 0.0, "signals": {}})
            h["score"] += 1.0 / (k + rank + 1)
            h["signals"]["vettoriale"] = round(sc, 3)
        codes = [c.lower() for c in code_tokens(question)]
        if codes:
            texts = self._texts(list(fused))
        for h in fused.values():
            if len(h["signals"]) == 2:
                h["score"] *= 1.15
            if codes:
                low = texts.get(h["id"], "").lower()
                for c in codes:
                    if c in low:
                        h["score"] *= 1.1
        return sorted(fused.values(), key=lambda h: h["score"], reverse=True)

    def _texts(self, ids: list[int]) -> dict[int, str]:
        out: dict[int, str] = {}
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            out.update({r[0]: r[1] for r in self.conn.execute(
                f"SELECT rowid, testo FROM chunks_fts WHERE rowid IN ({','.join('?' * len(part))})", part)})
        return out

    def _doc_dates(self, ids: list[int]) -> dict[int, str]:
        if not ids:
            return {}
        return {r[0]: r[1] or "" for r in self.conn.execute(
            f"SELECT c.id, d.doc_date FROM chunks c JOIN documents d ON d.id = c.document_id "
            f"WHERE c.id IN ({','.join('?' * len(ids))})", ids)}

    def _materialize(self, hits: list[dict], k: int, max_chars: int, per_doc: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        count: dict[int, int] = {}
        schede: dict[int, str] = {}
        if self.has_sintesi:
            from . import sintesi

            doc_ids = {r[0] for r in self.conn.execute(
                f"SELECT DISTINCT document_id FROM chunks WHERE id IN ({','.join('?' * len(hits[:200]))})",
                [h["id"] for h in hits[:200]])} if hits else set()
            schede = sintesi.brevi(self.conn, list(doc_ids), 300)
        for h in hits:
            row = self.conn.execute(
                """SELECT c.id, c.document_id, c.ord, c.page_start, c.page_end, c.heading, d.rel_path, d.file_name,
                          d.kind, d.doc_date, d.collection, d.pages, d.parent_id
                   FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ?""", (h["id"],)).fetchone()
            if row is None or count.get(row["document_id"], 0) >= per_doc:
                continue
            count[row["document_id"]] = count.get(row["document_id"], 0) + 1
            text = senza_letture(self.conn.execute("SELECT testo FROM chunks_fts WHERE rowid = ?",
                                                   (h["id"],)).fetchone()[0])
            letture = self._letture(row["id"]) if self.has_letture else []
            scheda = schede.pop(row["document_id"], None)
            pages = _pages_label(row["page_start"], row["page_end"])
            show_pages = pages and (row["pages"] or 0) > 1
            copies = [c[0] for c in self.conn.execute(
                "SELECT rel_path FROM documents WHERE duplicate_of = ? ORDER BY rel_path LIMIT 5",
                (row["document_id"],))]
            out.append({
                **({"copie_identiche": copies} if copies else {}),
                "chunk_id": row["id"], "document_id": row["document_id"], "file": row["rel_path"],
                "pagine": pages if show_pages else None, "sezione": row["heading"], "data": row["doc_date"],
                "tipo": row["kind"], "citazione": f"[{row['file_name']}" + (f", p. {pages}]" if show_pages else "]"),
                "testo": text if len(text) <= max_chars else text[:max_chars].rstrip() + " …",
                "punteggio": round(h["score"], 4), "segnali": h["signals"],
                **({"letture": letture} if letture else {}),
                **({"sintesi_documento": scheda} if scheda else {}),
            })
            if len(out) >= k:
                break
        return out

    def _letture(self, chunk_id: int) -> list[dict[str, Any]]:
        """The verified readings of a chunk, each with the texts it was read from."""
        r = self.conn.execute("SELECT dati FROM letture WHERE chunk_id = ?", (chunk_id,)).fetchone()
        if r is None:
            return []
        out = []
        for x in json.loads(r[0]).get("resolved") or []:
            fonti = []
            for f in x.get("refers_to") or []:
                d = self.conn.execute("SELECT rel_path, file_name FROM documents WHERE id = ?",
                                      (f.get("document_id"),)).fetchone()
                fonte: dict[str, Any] = {"document_id": f.get("document_id"), "file": d["rel_path"] if d else None,
                                         "pagina": f.get("page"), "inizia_con": f.get("quote")}
                if d:
                    fonte["citazione"] = f"[{d['file_name']}" + (f", p. {f['page']}]" if f.get("page") else "]")
                if f.get("relation"):
                    fonte["relazione"] = f["relation"]
                    fonte["testo"] = f.get("text")
                fonti.append(fonte)
            out.append({"frase": x.get("quote"), "si_legge": x.get("standalone"), "fonti": fonti})
        return out

    def scheda(self, document_id: int) -> dict[str, Any] | None:
        """The record card of a document (summary, type, date, verified facts with sentence and page), if any."""
        if not self.has_sintesi:
            return None
        from . import sintesi

        return sintesi.di_documenti(self.conn, [int(document_id)]).get(int(document_id))

    def trova_documenti(self, *, collection: str | None = None, path_contains: str | None = None,
                        name_contains: str | None = None, kinds: list[str] | None = None,
                        ext: str | list[str] | None = None, date_from: Any = None, date_to: Any = None,
                        min_pages: int | None = None, max_pages: int | None = None, status: str | None = None,
                        group_by: str | None = None, sort: str = "date", limit: int = 100,
                        in_scheda: str | None = None) -> dict[str, Any]:
        """Lists, counts and groupings over document metadata (never the text). Values are bound parameters; column
        names only come from the fixed tables above."""
        # identical copies are files too: they count, and each keeps its own path and date
        where = ["d.status = ?"] if status and status != "all" else ["1 = 1"]
        params: list[Any] = [status] if status and status != "all" else []
        if collection:
            where.append("d.collection LIKE ? ESCAPE '\\'")
            params.append(_like(collection))
        if path_contains:
            where.append("d.rel_path LIKE ? ESCAPE '\\'")
            params.append(_like(path_contains))
        kinds = [k for k in (kinds or []) if k != "*"]
        if kinds:
            where.append(f"d.kind IN ({','.join('?' * len(kinds))})")
            params.extend(kinds)
        if ext:
            exts = [e if e.startswith(".") else "." + e for e in ([ext] if isinstance(ext, str) else ext)]
            where.append(f"d.ext IN ({','.join('?' * len(exts))})")
            params.extend(e.lower() for e in exts)
        if date_from:
            where.append("d.doc_date >= ?")
            params.append(_as_date(date_from))
        if date_to:
            where.append("d.doc_date <= ?")
            params.append(_as_date(date_to))
        if min_pages is not None:
            where.append("d.pages >= ?")
            params.append(int(min_pages))
        if max_pages is not None:
            where.append("d.pages <= ?")
            params.append(int(max_pages))
        if in_scheda:
            if not store.has_table(self.conn, "sintesi_documenti"):
                return {"errore": "questo indice non ha schede dei documenti (fase AI 'sintesi' non eseguita)"}
            # every word in the card (summary, type, facts): parties, codes, amounts as the document writes them
            for w in [w for w in re.split(r"\s+", in_scheda.strip()) if w]:
                where.append("EXISTS (SELECT 1 FROM sintesi_documenti x WHERE x.document_id = d.id AND "
                             "(coalesce(x.sintesi, '') || ' ' || coalesce(x.tipo, '') || ' ' || x.fatti) "
                             "LIKE ? ESCAPE '\\')")
                params.append(_like(w))
        name_where, name_params = [], []
        if name_contains:
            words = [w for w in re.split(r"[\s_\-.]+", name_contains) if len(w) >= 2]
            name_where = ["d.file_name LIKE ? ESCAPE '\\'"]
            name_params = [_like(name_contains)]
            exact = self.conn.execute(f"SELECT count(*) FROM documents d WHERE {' AND '.join(where + name_where)}",
                                      params + name_params).fetchone()[0]
            if not exact and len(words) > 1:  # every word, anywhere in the path
                name_where = ["d.rel_path LIKE ? ESCAPE '\\'"] * len(words)
                name_params = [_like(w) for w in words]
        cond = " AND ".join(where + name_where)
        params = params + name_params
        with self.lock:
            tot = self.conn.execute(
                f"SELECT count(*), coalesce(sum(d.pages), 0), coalesce(sum(d.size_bytes), 0) FROM documents d "
                f"WHERE {cond}", params).fetchone()
            out: dict[str, Any] = {"totale": tot[0], "pagine_totali": tot[1], "mb_totali": round(tot[2] / 1048576, 1),
                                   "filtri": {k: v for k, v in {
                                       "collection": collection, "path_contains": path_contains,
                                       "name_contains": name_contains, "kinds": kinds or None, "ext": ext,
                                       "date_from": _as_date(date_from), "date_to": _as_date(date_to),
                                       "min_pages": min_pages, "max_pages": max_pages, "status": status,
                                       "in_scheda": in_scheda}.items() if v}}
            if group_by:
                if group_by not in _GROUPS:
                    return {"errore": f"group_by non valido: {group_by}. Valori: {', '.join(_GROUPS)}"}
                expr = _GROUPS[group_by]
                rows = self.conn.execute(
                    f"SELECT {expr} AS g, count(*) AS n, coalesce(sum(d.pages), 0) AS p, max(d.doc_date) AS last "
                    f"FROM documents d WHERE {cond} GROUP BY {expr} ORDER BY n DESC LIMIT ?",
                    params + [max(1, min(int(limit), 500))]).fetchall()
                out["gruppi"] = [{group_by: r["g"] or "-", "documenti": r["n"], "pagine": r["p"], "ultima_data": r["last"]}
                                 for r in rows]
                return out
            rows = self.conn.execute(
                f"""SELECT d.id, d.rel_path, d.file_name, d.kind, d.status, d.pages, d.size_bytes, d.doc_date,
                           d.doc_date_src, d.title, d.warning, d.duplicate_of
                    FROM documents d WHERE {cond} ORDER BY {_SORTS.get(sort, _SORTS['date'])} LIMIT ?""",
                params + [max(1, min(int(limit), 500))]).fetchall()
            brevi: dict[int, str] = {}
            if self.has_sintesi:
                from . import sintesi

                # a copy shows the card of the document it copies
                brevi = sintesi.brevi(self.conn, [r["duplicate_of"] or r["id"] for r in rows], 300)
        out["documenti"] = [{
            "document_id": r["id"], "file": r["rel_path"], "tipo": r["kind"], "stato": r["status"],
            "pagine": r["pages"], "kb": round((r["size_bytes"] or 0) / 1024), "data": r["doc_date"],
            "fonte_data": r["doc_date_src"], **({"titolo": r["title"]} if r["title"] else {}),
            **({"avviso": r["warning"]} if r["warning"] else {}),
            **({"copia_di": r["duplicate_of"]} if r["duplicate_of"] else {}),
            **({"sintesi": brevi[r["duplicate_of"] or r["id"]]} if (r["duplicate_of"] or r["id"]) in brevi else {}),
        } for r in rows]
        out["troncato"] = out["totale"] > len(rows)
        return out

    def leggi(self, document_id: int, pagine: str | int | list | None = None, max_chars: int = 30000) -> dict[str, Any]:
        """The text of the requested pages of a document (all if none), up to max_chars."""
        with self.lock:
            d = self.conn.execute("SELECT * FROM documents WHERE id = ?", (int(document_id),)).fetchone()
            if d is None:
                return {"errore": f"documento {document_id} non trovato"}
            if d["status"] == "duplicate" and d["duplicate_of"]:
                res = self.leggi(d["duplicate_of"], pagine, max_chars)
                res["nota"] = f"{d['rel_path']} è una copia identica di questo documento"
                return res
            wanted = parse_pages(pagine)
            q = "SELECT page_no, ocr, text_z FROM pages WHERE document_id = ?"
            args: list[Any] = [int(document_id)]
            if wanted:
                q += f" AND page_no IN ({','.join('?' * len(wanted))})"
                args += wanted
            rows = self.conn.execute(q + " ORDER BY page_no", args).fetchall()
            children = self.conn.execute("SELECT id, file_name, status FROM documents WHERE parent_id = ? ORDER BY id",
                                         (int(document_id),)).fetchall()
        out_pages, used, cut = [], 0, False
        for r in rows:
            t = store.unpack(r["text_z"])
            if used + len(t) > max_chars:
                t = t[: max(0, max_chars - used)] + " …"
                cut = True
            out_pages.append({"pagina": r["page_no"], "ocr": bool(r["ocr"]), "testo": t})
            used += len(t)
            if cut:
                break
        res: dict[str, Any] = {"document_id": d["id"], "file": d["rel_path"], "tipo": d["kind"], "stato": d["status"],
                               "pagine_totali": d["pages"], "data": d["doc_date"], "pagine": out_pages}
        if self.root:
            res["percorso_completo"] = str(Path(self.root) / d["rel_path"].split("!/")[0])
        if cut:
            res["troncato"] = f"testo oltre {max_chars} caratteri: chiedi meno pagine alla volta"
        if d["warning"]:
            res["avviso"] = d["warning"]
        if d["error"]:
            res["errore_estrazione"] = d["error"]
        scheda = self.scheda(d["id"])
        if scheda:
            res["scheda"] = scheda | {"nota": "scritta da Claude durante l'indicizzazione; ogni fatto porta la frase e "
                                              "la pagina del documento che lo afferma, verificate: cita quelle"}
        if children:
            res["allegati"] = [{"document_id": c["id"], "nome": c["file_name"], "stato": c["status"]} for c in children]
        return res

    def sfoglia(self, cartella: str = "", limit: int = 300) -> dict[str, Any]:
        """Subfolders and files of a folder (relative to the root, '' = the root)."""
        base = cartella.strip().strip("/").replace("\\", "/")
        prefix = base + "/" if base else ""
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, rel_path, kind, status, pages, size_bytes, doc_date FROM documents "
                "WHERE parent_id IS NULL AND rel_path LIKE ? ESCAPE '\\' ORDER BY rel_path",
                (prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%",)).fetchall()
        folders: dict[str, int] = {}
        files = []
        for r in rows:
            rest = r["rel_path"][len(prefix):]
            if "/" in rest:
                top = rest.split("/", 1)[0]
                folders[top] = folders.get(top, 0) + 1
            elif len(files) < limit:
                files.append({"document_id": r["id"], "nome": rest, "tipo": r["kind"], "stato": r["status"],
                              "pagine": r["pages"], "kb": round((r["size_bytes"] or 0) / 1024), "data": r["doc_date"]})
        return {"cartella": base or "/", "sottocartelle": [{"nome": k, "file": v} for k, v in sorted(folders.items())],
                "file": files, "file_totali_qui": sum(1 for r in rows if "/" not in r["rel_path"][len(prefix):])}

    def stato(self) -> dict[str, Any]:
        from .build import counts

        with self.lock:
            meta = {r["key"]: store.get_meta(self.conn, r["key"]) for r in self.conn.execute("SELECT key FROM meta")}
            meta["counts"] = counts(self.conn)
            if store.has_table(self.conn, "letture"):
                from . import risolutore, sintesi
                from .settings import get_settings

                ai = {"letture_dei_rimandi": risolutore.conta(self.conn, get_settings()),
                      "schede_dei_documenti": sintesi.conta(self.conn)}
                if any(v for d in ai.values() for v in d.values()):
                    meta["ai"] = (meta.get("ai") or {}) | ai
            meta["collections"] = [{"nome": r[0], "documenti": r[1]} for r in self.conn.execute(
                "SELECT collection, count(*) FROM documents WHERE collection <> '' GROUP BY collection "
                "ORDER BY count(*) DESC LIMIT 100")]
        meta.pop("last_build", None) if meta.get("last_build") and len(str(meta["last_build"])) > 20000 else None
        meta["file_indice"] = str(self.path)
        return meta
