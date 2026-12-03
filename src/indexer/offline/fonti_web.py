"""The citations of an answer as links: each opens, in the browser, the cited page with the passage highlighted.

A host shows the model's answer as text; a view (MCP Apps) can only sit where a tool is called, never inside a
sentence. So the citations in the text are Markdown links to a page this server serves on 127.0.0.1 only: the same
sources view (ui/fonti.html, in its page mode) with the same previews (fonti.py). The links carry everything they need
(document, page, phrase) and the port comes from the index path, so a link of an earlier answer still opens after
the server restarts.

Read-only like the rest of the server. Only requests addressed to 127.0.0.1 or localhost on its own port are served
(a web page that rebinds its own name to 127.0.0.1 is refused), and no response allows other origins to read it.
"""

from __future__ import annotations

import json
import logging
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlencode, urlsplit

from . import fonti as F

log = logging.getLogger("indexer.offline.fonti_web")

PORTA_BASE = 47100
PORTE = 800          # the port of an index: PORTA_BASE + a hash of its path, the next free one if taken
TENTATIVI = 20
MAX_CONTESTO_URL = 240

CSP = ("default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
       "connect-src 'self'; base-uri 'none'; form-action 'none'")


def porta_preferita(index_path: str | Path) -> int:
    key = str(Path(index_path).resolve()).lower().encode("utf-8")
    return PORTA_BASE + zlib.crc32(key) % PORTE


class FontiWeb:
    """The local page of the citations of one index."""

    def __init__(self, idx, vista_html: str) -> None:
        self.idx = idx
        self.vista = vista_html.encode("utf-8")
        self.porta: int | None = None
        self._server: ThreadingHTTPServer | None = None
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- start
    def avvia(self) -> int | None:
        """Serve on 127.0.0.1; the port, or None if none could be had."""
        with self._lock:
            if self._server is not None:
                return self.porta
            handler = self._handler()
            first = porta_preferita(self.idx.path)
            for n in range(TENTATIVI):
                porta = PORTA_BASE + (first - PORTA_BASE + n) % PORTE
                try:
                    srv = ThreadingHTTPServer(("127.0.0.1", porta), handler)
                except OSError:
                    continue
                srv.daemon_threads = True
                self._server, self.porta = srv, porta
                threading.Thread(target=srv.serve_forever, name="fonti-web", daemon=True).start()
                return porta
            log.warning("nessuna porta libera per le pagine delle fonti (%s-%s)", first, first + TENTATIVI)
            return None

    def ferma(self) -> None:
        with self._lock:
            if self._server is not None:
                self._server.shutdown()
                self._server.server_close()
                self._server = None

    # ---------------------------------------------------------------- links
    def link(self, document_id: int, pagina: int, frase: str = "", contesto: str = "") -> str | None:
        porta = self.avvia()
        if porta is None:
            return None
        q: dict[str, Any] = {"doc": document_id, "p": pagina}
        if frase:
            q["q"] = frase[:400]
        elif contesto:
            q["c"] = contesto[:MAX_CONTESTO_URL]
        # every reserved sign encoded: a "(" or ")" in the phrase would end the Markdown link
        return f"http://127.0.0.1:{porta}/fonte?" + urlencode(q, quote_via=quote, safe="")

    def link_fonti(self, fonti: list[Any]) -> dict[str, Any]:
        """The citations with their links, numbered by document in the order they are cited, ready to put in the
        text; and the list of the sources for the end of the answer."""
        with self.idx.lock:
            cit = F.citazioni(self.idx.conn, fonti)
            d = F.dati_vista(self.idx.conn, fonti)
        numero = {f["document_id"]: f["n"] for f in d["fonti"] if f["accessibile"]}
        info = {f["document_id"]: f for f in d["fonti"] if f["accessibile"]}
        out, elenco, visti = [], [], set()
        for c in cit:
            did = c["document_id"]
            if did not in numero:
                out.append({"file": c["file"], "pagina": c["pagina"], "errore": "documento non trovato in questo indice"})
                continue
            url = self.link(did, c["pagina"], c["frase"], c["contesto"])
            if url is None:
                return {"errore": "la pagina delle fonti non si avvia (nessuna porta libera su 127.0.0.1)"}
            n, doc = numero[did], info[did]
            many = (doc.get("pagine_totali") or 1) > 1 or doc.get("tipo") == "pdf"
            testo = f"{n} · p. {c['pagina']}" if many else f"{n}"
            out.append({"n": n, "document_id": did, "file": doc["file_name"], "pagina": c["pagina"],
                        "markdown": f"[{testo}]({url})"})
            if did not in visti:
                visti.add(did)
                dove = f" — {doc['cartella']}" if doc.get("cartella") else ""
                elenco.append(f"{n}. [{_md(doc['file_name'])}]({url}){_md(dove)}")
        res: dict[str, Any] = {
            "citazioni": out,
            "fonti": "**Fonti**\n" + "\n".join(elenco) if elenco else "",
            "come": "Metti ogni `markdown` subito dopo la frase che cita (es. «… 45 kW [2 · p. 3](…).»), nell'ordine "
                    "della risposta; in fondo, il blocco `fonti`. L'utente clicca e vede la pagina con il passaggio "
                    "evidenziato in giallo. Non cambiare i link.",
        }
        if d.get("corretti"):
            res["corretti"] = F.note_corretti(d).strip()
        return res

    # ---------------------------------------------------------------- requests
    def _handler(self):
        web = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "indice-fonti"

            def log_message(self, *args) -> None:  # stdout is the MCP channel: nothing may be printed there
                pass

            def _manda(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Security-Policy", CSP)
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code: int, data: Any) -> None:
                self._manda(code, json.dumps(data, ensure_ascii=False, default=str).encode("utf-8"),
                            "application/json; charset=utf-8")

            def do_GET(self) -> None:  # noqa: N802
                host = (self.headers.get("Host") or "").lower()
                if host not in (f"127.0.0.1:{web.porta}", f"localhost:{web.porta}"):
                    self._manda(403, b"forbidden", "text/plain; charset=utf-8")
                    return
                url = urlsplit(self.path)
                a = {k: v[0] for k, v in parse_qs(url.query).items()}
                try:
                    if url.path in ("/fonte", "/fonte/"):
                        self._manda(200, web.vista, "text/html; charset=utf-8")
                    elif url.path == "/api/vista":
                        fonte = {"document_id": a.get("doc"), "pagina": a.get("p"), "frase": a.get("q", ""),
                                 "contesto": a.get("c", ""), "file": a.get("file", "")}
                        with web.idx.lock:
                            self._json(200, F.dati_vista(web.idx.conn, [fonte]))
                    elif url.path == "/api/anteprima":
                        with web.idx.lock:
                            d = F.anteprima(web.idx.conn, web.idx.root, int(a.get("doc") or 0), int(a.get("p") or 1),
                                            a.get("q", ""), a.get("c", ""))
                        if d is None:
                            self._json(404, {"error": "documento non trovato in questo indice"})
                        else:
                            self._json(200, d)
                    else:
                        self._manda(404, b"not found", "text/plain; charset=utf-8")
                except (ValueError, TypeError) as exc:
                    self._json(400, {"error": str(exc)[:200]})
                except Exception as exc:  # noqa: BLE001
                    log.warning("pagina delle fonti: %s", exc)
                    self._json(500, {"error": f"errore: {str(exc)[:200]}"})

        return Handler


def _md(s: str) -> str:
    """Text for Markdown link text: the signs that would end or break the link escaped."""
    return "".join("\\" + ch if ch in "[]()*_`\\<>" else ch for ch in s)
