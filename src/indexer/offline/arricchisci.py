"""The AI phase of indexing, optional: what project-browser does with Claude while it indexes, on an index file.

    rimandi   the resolver (risolutore.py): passages whose meaning is written elsewhere — "idem c.s. ma DN 65",
              "va bene, procediamo con la seconda", "ai sensi dell'art. 12", an attachment that only its mail says
              what it is about — read out in full, verified on the sources, and put on the search surface of the
              passage (full text and vector). The passage's text never changes: the readings travel apart, with the
              texts they come from.
    sintesi   the record card of each document (sintesi.py): what it is, its type and date, the parties, amounts,
              deadlines, codes and decisions it states, each with the sentence and page that state it, verified.

Off by default, because it is the only part of the tool that sends document text out of the PC: to Claude, through
the Claude Code subscription of this PC (`claude -p`, no API key; the calls count in its usage limits) or through the
API (INDEXER_RESOLVER_VIA=api and ANTHROPIC_API_KEY; paid per token).

It runs after extraction, before the vectors, on the documents that are new or changed (or whose readings were
written with other settings). Every answer is cached in the index file (ai_cache) and every document is committed as
it is done: a run that stops — Ctrl+C, a usage limit, no network — resumes from there, without paying twice. When the
subscription's usage limit is reached the phase waits for the reset time Claude Code reports (up to
INDEXER_RESOLVER_ATTESA_MAX_H hours), then goes on; beyond that it stops and the next run picks it up.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from . import risolutore, sintesi, store
from .risolutore import Db, ErroreModello
from .settings import Settings

PAUSA_SENZA_ORA_S = 900


def disponibile(s: Settings) -> tuple[bool, str]:
    """Whether the AI phase can run, and if not why (without it the index works as before)."""
    return risolutore.disponibile(s)


def _somma(acc: dict, d: dict) -> None:
    for k, v in d.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            acc[k] = round(acc.get(k, 0) + v, 4)
        elif k == "errori":
            acc.setdefault("errori", []).extend(v)


def stima(conn: Any, s: Settings, *, rimandi: bool, sintesi_: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if rimandi:
        out["rimandi"] = risolutore.stima(conn, risolutore.da_risolvere(conn, s), s)
    if sintesi_:
        out["sintesi"] = sintesi.stima(conn, sintesi.da_fare(conn, s), s)
    return out


def _descrivi_stima(st: dict[str, Any]) -> str:
    parti = []
    if "rimandi" in st:
        r = st["rimandi"]
        parti.append(f"rimandi: {r['documenti']} documenti, {r['chiamate']} chiamate, ~{r['token_ingresso'] // 1000}k "
                     f"token in ingresso" + (f", ~{r['usd']} USD" if "usd" in r else ""))
    if "sintesi" in st:
        x = st["sintesi"]
        parti.append(f"sintesi: {x['documenti']} documenti, ~{x['token_ingresso'] // 1000}k token in ingresso")
    return "; ".join(parti)


def esegui(conn: Any, s: Settings, *, rimandi: bool, sintesi_: bool,
           progress: Callable[[str], None], client: Any = None,
           sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Run the phases asked for on the documents that need them. Returns a report per phase; never raises for a model
    error (the index stays usable, what is missing is done next time)."""
    if not (rimandi or sintesi_):
        return {}
    if client is None:
        ok, perche = disponibile(s)
        if not ok:
            progress(f"Fase AI saltata: {perche}")
            return {"saltata": perche}
    via = "API Anthropic" if risolutore.via_api(s) else "abbonamento Claude Code"
    store.set_meta(conn, "ai", {"rimandi": rimandi, "sintesi": sintesi_, "via": s.resolver_via,
                                "modello": s.resolver_model, "modello_sintesi": sintesi.modello_di(s)})
    conn.commit()
    st = stima(conn, s, rimandi=rimandi, sintesi_=sintesi_)
    desc = _descrivi_stima(st)
    if not any(v.get("documenti") for v in st.values()):
        progress("Fase AI: niente da fare (tutti i documenti sono già letti con queste impostazioni)")
        return {"stima": st}
    progress(f"Fase AI con {s.resolver_model} via {via} — {desc}")
    db = Db(conn)
    report: dict[str, Any] = {"stima": st}
    attesa_tot = 0.0
    fasi: list[tuple[str, Callable[[], list[int]], Callable[[list[int]], Any]]] = []
    if rimandi:
        fasi.append(("rimandi", lambda: risolutore.da_risolvere(conn, s),
                     lambda ids: risolutore.risolvi_documenti(db, ids, s, client=client, avanzamento=progress)))
    if sintesi_:
        fasi.append(("sintesi", lambda: sintesi.da_fare(conn, s),
                     lambda ids: sintesi.sintetizza(db, ids, s, client=client, avanzamento=progress)))
    for nome, da_fare, fai in fasi:
        acc: dict[str, Any] = {}
        tentativi_vuoti = 0
        while True:
            with db.lock:
                ids = da_fare()
            if not ids:
                break
            progress(f"Fase AI, {nome}: {len(ids)} documenti")
            prima = len(ids)
            try:
                _somma(acc, fai(ids).as_dict())
                # documents that failed (non-fatal: a refusal, an answer that skipped a passage) stay to do: one more
                # pass picks up what the cache now has, then they wait for the next run
                with db.lock:
                    rimasti = len(da_fare())
                if rimasti == 0 or rimasti >= prima or tentativi_vuoti >= 1:
                    if rimasti:
                        acc["rimasti"] = rimasti
                    break
                tentativi_vuoti += 1
            except ErroreModello as exc:
                if exc.costo:
                    acc["costo_usd"] = round(acc.get("costo_usd", 0) + exc.costo, 4)
                if exc.limite:
                    adesso = datetime.now().astimezone()
                    fino = (exc.riprende + timedelta(minutes=2)) if exc.riprende else \
                        adesso + timedelta(seconds=PAUSA_SENZA_ORA_S)
                    attesa = max(60.0, (fino - adesso).total_seconds())
                    if attesa_tot + attesa <= s.resolver_attesa_max_h * 3600:
                        progress(f"Limite d'uso di Claude raggiunto: riprendo alle {fino.strftime('%H:%M del %d/%m')} "
                                 "(Ctrl+C per fermare: l'indice è già usabile, e rilanciando si riprende da qui)")
                        sleep(attesa)
                        attesa_tot += attesa
                        continue
                acc["fermata"] = str(exc)
                report[nome] = acc
                progress(f"Fase AI fermata: {exc}. L'indice è usabile; rilanciando si riprende da dove è arrivata.")
                if not risolutore.via_api(s) and re.search(r"authenticat|oauth|log ?in|token", str(exc), re.I):
                    progress("  Claude Code non ha un accesso valido su questo PC: apri un terminale, lancia `claude` e "
                             "accedi (/login), poi rilancia. Per un'attività pianificata: `claude setup-token` e "
                             "INDEXER_CLAUDE_OAUTH_TOKEN.")
                return report
        report[nome] = acc
        if acc:
            progress(f"Fase AI, {nome}: " + ", ".join(f"{k} {v}" for k, v in acc.items() if k != "errori"))
    return report
