"""Words for the full-text index: language guess, stems, stopwords and the FTS5 query.

archivio-core indexes every chunk twice in PostgreSQL: once with the ``simple`` dictionary (exact words, codes, names)
and once with the dictionary of the chunk's language (italian, german, english stems), and queries both. SQLite has no
language dictionaries, so the same two surfaces are built here by hand: the FTS5 column ``testo`` holds the words as
written, the column ``radici`` holds their Snowball stems in the chunk's language. A query term matches either its
exact form in ``testo`` or any of its stems (it, de, en) in ``radici``: the question's language is not known, the
document's is.
"""

from __future__ import annotations

import functools
import re
import unicodedata

LANGS = ("italian", "german", "english")

_WORD = re.compile(r"\w+", re.U)
# a query term: a word, or a code with inner separators kept together ("E-201", "13.04.04.01", "DN200/50")
_TERM = re.compile(r"\w+(?:[.\-/]\w+)*", re.U)

STOP: dict[str, frozenset[str]] = {
    "italian": frozenset(["a", "ad", "al", "alla", "alle", "allo", "agli", "ai", "anche", "avere", "c", "che", "chi", "ci", "come", "con", "contro", "cui", "da", "dal", "dalla", "dalle", "dallo", "dagli", "dai", "degli", "dei", "del", "della", "delle", "dello", "di", "dove", "e", "ed", "è", "era", "essere", "fra", "gli", "ha", "hanno", "ho", "i", "il", "in", "io", "la", "le", "lei", "lo", "loro", "lui", "ma", "me", "mi", "ne", "nei", "nel", "nella", "nelle", "nello", "negli", "noi", "non", "o", "per", "perché", "più", "però", "qual", "quale", "quali", "quando", "quanto", "questa", "queste", "questi", "questo", "se", "sei", "si", "sia", "siamo", "sono", "su", "sua", "sue", "sui", "sul", "sulla", "sulle", "sullo", "suo", "suoi", "ti", "tra", "tu", "tua", "tue", "tuo", "tuoi", "un", "una", "uno", "vi", "voi"]),
    "german": frozenset(["aber", "als", "am", "an", "auch", "auf", "aus", "bei", "bin", "bis", "bist", "da", "damit", "dann", "das", "dass", "dem", "den", "der", "des", "die", "dies", "diese", "diesem", "diesen", "dieser", "dieses", "doch", "dort", "du", "durch", "ein", "eine", "einem", "einen", "einer", "eines", "er", "es", "für", "hat", "hatte", "hier", "ich", "ihr", "im", "in", "ist", "ja", "jede", "jedem", "jeden", "jeder", "jedes", "kann", "kein", "keine", "mit", "nach", "nicht", "noch", "nur", "ob", "oder", "ohne", "sein", "seine", "sich", "sie", "sind", "so", "über", "um", "und", "uns", "unter", "vom", "von", "vor", "war", "was", "weil", "welche", "welcher", "wenn", "wer", "wie", "wir", "wird", "wo", "zu", "zum", "zur"]),
    "english": frozenset(["a", "about", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "do", "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "no", "not", "of", "on", "or", "our", "so", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "to", "up", "was", "we", "were", "what", "when", "where", "which", "who", "why", "will", "with", "you", "your"]),
}
ALL_STOP = frozenset().union(*STOP.values())


def fold(text: str) -> str:
    """NFKC + casefold: the same word becomes the same string (precomposed or combining accents, PDF ligatures)."""
    return unicodedata.normalize("NFKC", text).casefold()


def guess_language(text: str) -> str | None:
    """italian | german | english | None, by stopword frequency. Good enough to pick a stemmer, and dependency-free."""
    words = _WORD.findall(fold(text[:6000]))
    if len(words) < 8:
        return None
    counts = {lang: sum(1 for w in words if w in STOP[lang]) for lang in LANGS}
    best = max(counts, key=counts.__getitem__)
    return best if counts[best] >= max(2, len(words) // 40) else None


@functools.cache
def _stemmer(lang: str):
    try:
        import snowballstemmer
    except ImportError:
        return None
    return snowballstemmer.stemmer(lang)


@functools.lru_cache(maxsize=200_000)
def stem(word: str, lang: str) -> str:
    st = _stemmer(lang)
    return st.stemWord(word) if st is not None else word


def stems_text(text: str, lang: str | None) -> str:
    """The ``radici`` column: every word of the chunk replaced by its stem in the chunk's language. Text with no
    recognisable language (tables, lists of codes: no stopwords to count) gets the stems of all three languages, so
    "pompe" still finds a spreadsheet row that says "Pompa"."""
    words = [w for w in _WORD.findall(fold(text)) if not w.isdigit()]
    if lang:
        return " ".join(stem(w, lang) for w in words)
    out: list[str] = []
    for w in words:
        out.extend(dict.fromkeys(stem(w, lg) for lg in LANGS))
    return " ".join(out)


def _quote(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


def query_terms(query: str) -> list[str]:
    """The terms of a question that carry meaning: stopwords out, unless nothing else is left."""
    terms = [t for t in _TERM.findall(fold(query)) if t.strip("._-/")]
    useful = [t for t in terms if t not in ALL_STOP and (len(t) > 1 or t.isdigit())]
    return useful or terms


def term_expr(term: str) -> str:
    parts = _WORD.findall(term)
    if not parts:
        return ""
    if len(parts) > 1:  # a code: its pieces, adjacent and in order
        return "testo : " + _quote(" ".join(parts))
    w = parts[0]
    stems = sorted({stem(w, lang) for lang in LANGS} - {""}) if not w.isdigit() else []
    if not stems:
        return "testo : " + _quote(w)
    return "(testo : " + _quote(w) + " OR radici : (" + " OR ".join(_quote(s) for s in stems) + "))"


def fts_query(query: str, mode: str = "and") -> str:
    """FTS5 MATCH expression: every term required (``and``) or any term (``or``)."""
    exprs = [e for e in (term_expr(t) for t in query_terms(query)) if e]
    if not exprs:
        return ""
    return (" AND " if mode == "and" else " OR ").join(exprs)


_CODE = re.compile(r"\b(?=[\w\-./]*\d)[A-Za-z]{0,6}\d[\w\-./]*\b")


def code_tokens(query: str) -> list[str]:
    """Identifier-like tokens (codes, numbers with letters): an exact match on them earns a small boost."""
    return [c for c in _CODE.findall(query) if len(c) >= 3]
