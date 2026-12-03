"""Which path a question takes. Invariant 5: structured, numeric and temporal questions never reach vector search.

Ported from archivio-core (``archivio.route.decidi``), without the department's folder vocabulary:

    structured  a question about the archive (count, list, latest, a period) and something to filter on
                -> metadata filters, lexical only, ordered by date
    lookup      the question *is* an identifier (a code, a file name) -> lexical only
    semantic    everything else -> hybrid (lexical + vectors + fusion)

A vector branch that cannot rank a question is not neutral: an irrelevant chunk at rank 1 of a weak list is worth
1/61 in RRF and beats a good chunk at rank 10 of the strong list (1/70). A branch that cannot rank must return
nothing. Every decision carries its reason, and travels with the results.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from .lexis import fold

STRUCTURED = "strutturata"
LOOKUP = "lookup"
SEMANTIC = "semantica"

_RE_WORD = re.compile(r"\w+", re.U)
_RE_CODE = re.compile(r"\b(?=[\w\-./]*\d)[A-Za-z]{0,6}\d[\w\-./]*\b")
_RE_DATE = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")
_RE_DATE_ISO = re.compile(r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b")

MONTHS = {"gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4, "maggio": 5, "giugno": 6, "luglio": 7,
          "agosto": 8, "settembre": 9, "ottobre": 10, "novembre": 11, "dicembre": 12,
          # "mai" (German May) is left out on purpose: in Italian it means "never"
          "januar": 1, "jänner": 1, "februar": 2, "feber": 2, "märz": 3, "maerz": 3, "april": 4, "juni": 6,
          "juli": 7, "august": 8, "september": 9, "oktober": 10, "november": 11, "dezember": 12,
          "january": 1, "february": 2, "march": 3, "may": 5, "june": 6, "july": 7, "october": 10, "december": 12}

AFTER_STRICT = {"dopo", "after", "nach", "successivi", "successive", "successivo", "successiva"}
FROM_INCL = {"dal", "dalla", "dall", "dai", "partire", "since", "seit", "ab"}
BEFORE_STRICT = {"prima", "before", "vor", "precedenti", "antecedenti", "anteriori"}
UNTIL_INCL = {"entro", "fino", "until", "till", "bis"}

COUNT = {"quanti", "quante", "numero", "conta", "totale", "viele", "wieviele", "anzahl", "many", "count"}
LIST = {"elenca", "elenco", "lista", "elencami", "mostrami", "list", "liste", "zeige", "zeig", "auflisten", "show"}
LIST_IF_FOLLOWED = {"quali", "quale", "welche", "which"}
RECENT = {"ultimo", "ultima", "ultimi", "ultime", "recente", "recenti", "aggiornato", "aggiornati",
          "letzte", "letzten", "neueste", "neuesten", "aktuellste", "latest", "last", "newest"}
OBJECTS = {"file", "files", "documento", "documenti", "allegato", "allegati", "cartella", "cartelle",
           "dokument", "dokumente", "datei", "dateien", "unterlagen", "ordner", "anhang", "anhänge", "documents",
           "document", "folder", "folders", "attachment", "attachments"}
NOISE = {"il", "lo", "la", "gli", "le", "un", "uno", "una", "del", "dello", "della", "dei", "delle", "di", "da",
         "cerca", "cercami", "trova", "trovami", "apri", "vedi", "documento", "documenti", "file", "codice",
         "numero", "pratica", "pos", "suche", "finde", "öffne", "find", "open", "the", "search", "code"}

KINDS: dict[str, tuple[str, ...]] = {
    "pdf": ("pdf",), "pdfs": ("pdf",), "mail": ("mail",), "email": ("mail",), "e-mail": ("mail",),
    "mails": ("mail",), "emails": ("mail",), "posta": ("mail",), "msg": ("mail",), "eml": ("mail",),
    "excel": ("office",), "xls": ("office",), "xlsx": ("office",), "word": ("office",), "docx": ("office",),
    "office": ("office",), "powerpoint": ("office",), "pptx": ("office",),
    "foto": ("image",), "fotografie": ("image",), "immagine": ("image",), "immagini": ("image",),
    "bild": ("image",), "bilder": ("image",), "fotos": ("image",), "photos": ("image",), "images": ("image",),
    "scansione": ("pdf", "image"), "scansioni": ("pdf", "image"), "scan": ("pdf", "image"), "scans": ("pdf", "image"),
    "csv": ("text",), "txt": ("text",), "zip": ("archive",), "rar": ("archive",),
    "dwg": ("cad",), "dxf": ("cad",), "cad": ("cad",), "autocad": ("cad",), "ifc": ("cad",), "bim": ("cad",),
    "revit": ("cad",)}  # not "audio"/"video": in a building project they are mostly systems, not recordings

_EMPTY = {"ci", "sono", "che", "chi", "con", "per", "nel", "nella", "nelle", "negli", "sul", "sulla", "delle",
          "dei", "degli", "della", "dello", "del", "una", "uno", "gli", "stato", "stata", "mi", "ce",
          "e", "ed", "il", "lo", "la", "le", "un", "di", "da", "in", "su", "tra", "fra", "al", "alla", "ai",
          "tutti", "tutte", "anno", "mese", "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "von",
          "vom", "im", "mit", "und", "für", "zum", "zur", "auf", "alle", "gibt", "es", "sind", "wie", "jahr", "monat",
          "the", "of", "for", "all", "are", "there", "from", "between", "year", "month", "on", "to", "a", "an",
          "is", "were", "was", "how", "what", "which"}
_LISTABLE = OBJECTS | set(KINDS)

FILTERS = ("collection", "kinds", "date_from", "date_to")


@dataclass(frozen=True)
class Route:
    path: str
    filters: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    vectors: bool = True
    by_date: bool = False
    metadata_only: bool = False    # nothing left to search in the text: the answer is in the metadata

    def __post_init__(self) -> None:
        # enforced, not hoped for: a "structured" question with no filter would silently fall back to vectors
        if self.path not in (STRUCTURED, LOOKUP, SEMANTIC):
            raise ValueError(f"percorso sconosciuto: {self.path}")
        if self.path == STRUCTURED:
            if not any(self.filters.get(k) for k in FILTERS):
                raise ValueError("percorso strutturato senza filtri")
            if self.vectors:
                raise ValueError("percorso strutturato con ramo vettoriale acceso")
        if self.path == LOOKUP and self.vectors:
            raise ValueError("lookup con ramo vettoriale acceso")

    def as_dict(self) -> dict[str, Any]:
        f = {k: (v.isoformat() if isinstance(v, date) else v) for k, v in self.filters.items() if v}
        d: dict[str, Any] = {"percorso": self.path, "motivo": self.reason, "vettoriale": self.vectors, "filtri": f}
        if self.metadata_only:
            d["solo_metadati"] = True
        return d


def decide(question: str, *, explicit: dict[str, Any] | None = None, enabled: bool = True) -> Route:
    """Route a question. ``explicit`` filters from the caller always win over the inferred ones."""
    explicit = {k: v for k, v in (explicit or {}).items() if v}
    if not enabled:
        return Route(SEMANTIC, dict(explicit), "instradamento disattivato")
    q = fold(question)
    words = _RE_WORD.findall(q)
    wset = set(words)
    inferred = _inferred_filters(q, words)
    codes = [c for c in _RE_CODE.findall(question) if len(c) >= 3]

    if codes and len(words) <= 6 and not (wset & (COUNT | LIST | RECENT)):
        useful = [w for w in words if len(w) > 2 and not any(ch.isdigit() for ch in w)]
        if len(useful) <= 2 and all(w in NOISE for w in useful):
            return Route(LOOKUP, dict(explicit), "identificativo esatto (" + ", ".join(codes[:3]) +
                         "): solo ricerca lessicale", vectors=False)

    markers = []
    if wset & COUNT:
        markers.append("conteggio")
    if wset & LIST or any(w in LIST_IF_FOLLOWED and n in _LISTABLE for w, n in zip(words, words[1:])):
        markers.append("elenco")
    if wset & RECENT:
        markers.append("recenza")
    if inferred.get("date_from") or inferred.get("date_to"):
        markers.append("periodo")
    about_docs = bool(wset & OBJECTS) or bool(inferred.get("kinds"))
    if markers and about_docs:
        filters = {**inferred, **explicit}
        free = free_terms(words)
        if any(filters.get(k) for k in FILTERS):
            return Route(STRUCTURED, filters, "domanda sull'archivio (" + "+".join(markers) + "): filtri, niente vettori"
                         + ("" if free else ", risposta dai metadati"),
                         vectors=False, by_date="recenza" in markers, metadata_only=not free)
        if not free:   # "how many documents are there", "the latest files"
            return _metadata_route(markers, explicit)
        return Route(SEMANTIC, dict(explicit), "marcatori strutturali (" + "+".join(markers) +
                     ") ma nessun filtro deducibile: ricerca piena; per un elenco completo usa trova_documenti")
    return Route(SEMANTIC, dict(explicit), "domanda di significato: ricerca ibrida")


def _metadata_route(markers: list[str], explicit: dict[str, Any]) -> Route:
    # "how many documents are there", "the latest files": no filter, but the answer is still in the metadata.
    # Route expresses it with an always-true filter on kinds so the structured invariant holds.
    return Route(STRUCTURED, {**explicit, "kinds": ["*"]}, "domanda sull'archivio (" + "+".join(markers) +
                 "): risposta dai metadati", vectors=False, by_date="recenza" in markers, metadata_only=True)


def free_terms(words: list[str]) -> list[str]:
    used = (COUNT | LIST | LIST_IF_FOLLOWED | RECENT | OBJECTS | NOISE | _EMPTY | set(MONTHS) | set(KINDS)
            | AFTER_STRICT | FROM_INCL | BEFORE_STRICT | UNTIL_INCL)
    return [w for w in words if w not in used and not any(ch.isdigit() for ch in w) and len(w) > 2]


def _inferred_filters(q: str, words: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    kinds = sorted({k for w in words if w in KINDS for k in KINDS[w]})
    if kinds:
        out["kinds"] = kinds
    d0, d1 = period(q, words)
    if d0:
        out["date_from"] = d0
    if d1:
        out["date_to"] = d1
    return out


def _date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _month_end(y: int, m: int) -> date:
    return (date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)) - timedelta(days=1)


def period(q: str, words: list[str]) -> tuple[date | None, date | None]:
    """The date interval a question names: 'nel 2024', 'da marzo 2025', 'dopo il 12/03/2025', 'dal 2023 al 2025'.
    First the named period, then the operator decides which side to keep: 'after' and 'before' exclude it, 'from' and
    'until' include it."""
    full = sorted(filter(None, [_date(int(y), int(m), int(d)) for d, m, y in _RE_DATE.findall(q)]
                         + [_date(int(y), int(m), int(d)) for y, m, d in _RE_DATE_ISO.findall(q)]))
    rest = _RE_DATE_ISO.sub(" ", _RE_DATE.sub(" ", q))
    years = [int(a) for a in re.findall(r"\b((?:19|20)\d{2})\b", rest)]
    months = [MONTHS[w] for w in words if w in MONTHS]
    p = set(words)
    lo = "strict" if p & AFTER_STRICT else ("incl" if p & FROM_INCL else None)
    hi = "strict" if p & BEFORE_STRICT else ("incl" if p & UNTIL_INCL else None)
    if len(full) >= 2:
        return full[0], full[-1]
    if full:
        start = end = full[0]
        interval = False
    elif years and months:
        y0, y1 = min(years), max(years)
        m0, m1 = (months[0], months[-1]) if y0 != y1 else (min(months), max(months))
        start, end = date(y0, m0, 1), _month_end(y1, m1)
        interval = y0 != y1 or m0 != m1
    elif years:
        start, end = date(min(years), 1, 1), date(max(years), 12, 31)
        interval = len(set(years)) > 1
    else:
        return None, None
    if interval:
        return start, end
    if lo and not hi:
        return (end + timedelta(days=1) if lo == "strict" else start), None
    if hi and not lo:
        return None, (start - timedelta(days=1) if hi == "strict" else end)
    return start, end
