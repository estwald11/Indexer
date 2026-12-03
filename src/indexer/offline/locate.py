"""Dove sta, sulla pagina, il passaggio a cui si riferisce una citazione della chat.

La citazione porta di norma una frase breve copiata dal documento («…»)
se manca (risposte vecchie) o non si trova si
usano le frasi che la risposta riporta tra virgolette, poi le parole della frase che precede la citazione, spesso in
un'altra lingua del documento: lì contano soprattutto numeri e parole rare, e servono prove forti. Il risultato sono
rettangoli in frazioni della pagina, da disegnare sopra l'anteprima (fonti.py, la vista delle fonti dell'indice).

Viene da Project Agent (archivio/locate.py), con gli stessi criteri.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

# parole che non distinguono un passaggio dall'altro (italiano, tedesco, inglese)
_STOP = set("""
il lo la i gli le un una uno di da del della dei delle dello degli al alla ai alle allo agli dal dalla dai dalle nel
nella nei nelle sul sulla sui sulle con per tra fra che chi non come anche più meno sono essere viene vengono è ed od
o e a in su se ma questo questa questi queste quello quella deve devono può possono tutto tutti tutte ogni
der die das den dem des ein eine einer einem einen eines und oder mit von zu zur zum im in am an auf für bei aus
nach ist sind wird werden wurde nicht auch als wie bis durch über unter sowie gemäß sich es sie er wir alle jede
the of and or to in on for with by from is are be as at this that
""".split())


@dataclass
class Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    line: tuple


# articoli e preposizioni apostrofati: "l'automazione" e "dell'automazione" sono "automazione"
_ELISIONE = re.compile(r"^(?:[ldcsnm]|un|gl|dell|dall|nell|sull|all|coll|quest|quell|tutt)['’`]")


def _key(tok: str) -> str:
    """Parola ridotta a confronto: numeri solo cifre ("340.723,80" = "34072380"), codici di lettere e cifre interi
    ("SLPSXX2", "H26-008", "E6SX64"), parole minuscole e troncate a 8 lettere (flessioni: "Lüftungsanlage"/"Lüftungsanlagen")."""
    t = _ELISIONE.sub("", tok.lower())
    if any(ch.isdigit() for ch in t):
        if sum(ch.isalpha() for ch in t) >= 2:
            return "=" + "".join(ch for ch in t if ch.isalnum())
        d = "".join(ch for ch in t if ch.isdigit())
        return "#" + d if d else ""
    t = "".join(ch for ch in t if ch.isalnum())
    if len(t) < 3 or t in _STOP:
        return ""
    return t[:8]


_SPLIT = re.compile(r"[\s/()\[\]«»\"“”„:;!?]+")


def _tokens(text: str) -> list[str]:
    return [k for k in (_key(t) for t in _SPLIT.split(text or "")) if k]


def _weight(k: str) -> float:
    """Un codice o un numero di tre cifre distingue un passaggio più di una parola; un anno ("2025") o un numero
    piccolo poco: compaiono in ogni intestazione e in ogni data."""
    if k.startswith("="):
        return 3.0
    if not k.startswith("#"):
        return 1.0
    return 1.5 if len(k) < 4 or re.fullmatch(r"#(19|20)\d\d", k) else 3.0


def context_ok(score: float, hits: int, total: float) -> bool:
    """Basta la frase della risposta (parafrasata, spesso tradotta) per dire dov'è il passaggio? Solo con prove forti:
    almeno due parole in comune e quattro punti (un numero di tre cifre o un codice valgono tre), oppure tre parole
    se sono buona parte di quello che la frase dice. Tre parole qualsiasi ("relazione", "impianto", "elettrico") di una
    frase lunga stanno anche nelle intestazioni: meglio nessun riquadro che uno sbagliato, la pagina è comunque quella
    citata."""
    return hits >= 2 and (score >= 4.0 or (score >= 3.0 and score >= 0.4 * total))


def _rects(words: list[Word], i: int, j: int) -> list[list[float]]:
    """Un rettangolo per riga fra la parola i e la j comprese."""
    by_line: dict[tuple, list[Word]] = {}
    for w in words[i:j + 1]:
        by_line.setdefault(w.line, []).append(w)
    return [[min(w.x0 for w in ws), min(w.y0 for w in ws), max(w.x1 for w in ws), max(w.y1 for w in ws)]
            for ws in by_line.values()]


def _simile(a: str, b: str) -> bool:
    """La stessa parola letta male dall'OCR, o corretta dall'agent copiandola ("Vertraq"/"Vertrag", "autorizazioni"):
    parole di almeno 5 lettere quasi uguali. Numeri e codici restano esatti: una cifra diversa è un altro importo."""
    if a[0] in "#=" or b[0] in "#=":
        return False
    return min(len(a), len(b)) >= 5 and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.8


# frasi della risposta riportate tra virgolette: di solito copiate dal documento ("eventuali autorizzazioni/…")
_VIRGOLETTE = re.compile(r'«([^«»]{8,300})»|“([^“”]{8,300})”|„([^„“”]{8,300})[“”]|"([^"]{8,300})"')


def frammenti(text: str) -> list[str]:
    """Le frasi tra virgolette di un testo con almeno tre parole utili, le più lunghe prima."""
    out = [next(g for g in m.groups() if g) for m in _VIRGOLETTE.finditer(text or "")]
    return sorted((f for f in out if len(_tokens(f)) >= 3), key=lambda f: -len(_tokens(f)))


def locate(words: list[Word], quote: str = "", context: str = "") -> tuple[list[list[float]], str]:
    """(rettangoli, come): come = "quote" se trovata la frase copiata (o una frase tra virgolette della risposta),
    "context" se trovata dalle parole della frase della risposta, "" se niente di abbastanza sicuro."""
    # le parole della pagina si spezzano come quelle della frase: "09/10/2025", "autorizzazioni/permessi/oneri"
    keys: list[str] = []
    at: list[int] = []  # parola della pagina di ogni pezzo
    for n, w in enumerate(words):
        for k in _tokens(w.text):
            keys.append(k)
            at.append(n)
    if not keys:
        return [], ""
    distinct = set(keys)

    def mapped(q: list[str], fuzzy: bool) -> list[str | None]:
        """Le parole della pagina come parole della frase: uguali o, per una frase copiata, quasi uguali (OCR); None
        se non ci sono. Le parole di una frase della risposta restano esatte: quasi uguali ce ne sono troppe."""
        want = set(q)
        alias = {k: next((x for x in want if _simile(k, x)), None) for k in distinct - want} if fuzzy else {}
        return [k if k in want else alias.get(k) for k in keys]

    def best_window(q: list[str], span: int, fuzzy: bool) -> tuple[float, int, int, int, list]:
        """(punteggio, primo pezzo, ultimo pezzo, parole distinte in comune, parole riconosciute). A parità di
        punteggio vince il passaggio con le parole nell'ordine della frase, poi il più corto: "03/09/2025 ALLEGATO …
        09/10/2025" ha le stesse parole di "ALLEGATO … 09/10/2025", ma l'anno in testa viene dalla riga prima."""
        mk = mapped(q, fuzzy)
        best, rank = (0.0, -1, -1, 0), (0.0, 0, 0)
        for a in range(len(mk)):
            if mk[a] is None:
                continue
            seen: set[str] = set()
            score, last = 0.0, a
            for b in range(a, min(len(mk), a + span)):
                k = mk[b]
                if k is not None and k not in seen:
                    seen.add(k)
                    score += _weight(k)
                    last = b
            if score < rank[0]:
                continue
            order = sum(m.size for m in SequenceMatcher(None, q, mk[a:last + 1], autojunk=False).get_matching_blocks())
            r = (score, order, a - last)
            if r > rank:
                best, rank = (score, a, last, len(seen)), r
        return (*best, mk)

    def as_quote(quote: str) -> list[list[float]] | None:
        q = _tokens(quote)
        if not q:
            return None
        total = sum(_weight(k) for k in set(q))
        score, a, b, _, _ = best_window(q, len(q) + max(3, len(q) // 2), True)
        if a < 0 or score < 0.6 * total:
            return None
        i, j = at[a], at[b]
        # le parole comuni in testa e in coda alla frase ("Die Gruppe…") non contano nel punteggio, ma fanno
        # parte del passaggio: il riquadro le comprende se sulla pagina sono proprio quelle
        raw = [re.sub(r"\W", "", t.lower()) for t in quote.split()]
        first, last = keys[a], keys[b]
        lead = next((n for n, t in enumerate(quote.split()) if first in _tokens(t)), 0)
        tail = next((n for n, t in enumerate(reversed(quote.split())) if last in _tokens(t)), 0)
        plain = lambda w: re.sub(r"\W", "", w.text.lower())  # noqa: E731
        while lead and i > 0 and plain(words[i - 1]) == raw[lead - 1]:
            i -= 1
            lead -= 1
        while tail and j + 1 < len(words) and plain(words[j + 1]) == raw[len(raw) - tail]:
            j += 1
            tail -= 1
        return _rects(words, i, j)

    # 1) la frase copiata nella citazione; 2) una frase che la risposta riporta tra virgolette
    for f in ([quote] if quote else []) + frammenti(context):
        rects = as_quote(f)
        if rects:
            return rects, "quote"

    c = _tokens(context)
    if c:
        total = sum(_weight(k) for k in set(c))
        score, a, b, hits, mk = best_window(c, 30, False)
        if a >= 0 and context_ok(score, hits, total):
            # una riga ai bordi con una sola parola comune ("L'offerta" a inizio della riga dopo) è quasi sempre il
            # passaggio successivo, non questo
            found = [n for n in range(a, b + 1) if mk[n] is not None]
            # il passaggio è un pezzo continuo: righe lontane dalle altre (intestazione della pagina, "Relazione …
            # impianto elettrico", sopra un titolo che dice il resto) sono un altro passaggio; si tiene il gruppo di
            # righe vicine con più prove, se da solo basta
            h = sorted(words[at[n]].y1 - words[at[n]].y0 for n in found)[len(found) // 2] or 0.01
            groups: list[list[int]] = [[found[0]]]
            for n in found[1:]:
                prev = words[at[groups[-1][-1]]]
                if words[at[n]].y0 - prev.y1 > 2.5 * h or prev.y0 - words[at[n]].y1 > 2.5 * h:
                    groups.append([n])
                else:
                    groups[-1].append(n)
            if len(groups) > 1:
                val = lambda g: (sum(_weight(k) for k in {mk[n] for n in g}), len({mk[n] for n in g}))  # noqa: E731
                g = max(groups, key=val)
                if not context_ok(*val(g), total):
                    return [], ""
                found = g
            lines = [words[at[n]].line for n in found]
            edge = lambda n: mk[n][0] not in "#="  # noqa: E731
            while len(set(lines)) > 1 and lines.count(lines[-1]) == 1 and edge(found[-1]):
                found.pop()
                lines.pop()
            while len(set(lines)) > 1 and lines.count(lines[0]) == 1 and edge(found[0]):
                found.pop(0)
                lines.pop(0)
            # la risposta parafrasa: si evidenziano le righe intere, dalla prima all'ultima parola comune
            i, j = at[found[0]], at[found[-1]]
            while i > 0 and words[i - 1].line == words[i].line:
                i -= 1
            while j + 1 < len(words) and words[j + 1].line == words[j].line:
                j += 1
            return _rects(words, i, j), "context"
    return [], ""


def _ocr_words(img, line_tag: str = "ocr") -> list[Word]:
    from .extract.ocr import ocr_data

    d, (iw, ih) = ocr_data(img)
    out = []
    for n, t in enumerate(d["text"]):
        if not t or not t.strip():
            continue
        x, y, w, h = d["left"][n], d["top"][n], d["width"][n], d["height"][n]
        out.append(Word(x / iw, y / ih, (x + w) / iw, (y + h) / ih, t,
                        (line_tag, d["block_num"][n], d["par_num"][n], d["line_num"][n])))
    return out


def page_words(pdf_page, ocr: bool = True) -> tuple[list[Word], bool]:
    """Parole della pagina con posizione, in frazioni della pagina come la mostra l'anteprima (ruotata, se il PDF
    dice /Rotate: succede spesso con le scansioni). Sono le stesse parole dell'indice, perché la frase citata viene
    da lì: il testo della pagina se ne ha abbastanza, altrimenti quel testo più l'OCR della stessa immagine e con le
    stesse impostazioni dell'indicizzazione (extract.pdf). Un OCR diverso (altra risoluzione, a colori) legge parole
    diverse e la frase non si ritrova. Restituisce (parole, lette con OCR)."""
    import pymupdf

    from .extract import ocr as _ocr
    from .extract.pdf import needs_ocr, render_for_ocr

    W, H = pdf_page.rect.width or 1, pdf_page.rect.height or 1
    rot = pdf_page.rotation_matrix  # le parole del testo sono date sulla pagina non ruotata
    words = []
    for x0, y0, x1, y1, t, b, ln, _ in pdf_page.get_text("words"):
        if t.strip():
            r = pymupdf.Rect(x0, y0, x1, y1) * rot
            words.append(Word(r.x0 / W, r.y0 / H, r.x1 / W, r.y1 / H, t, (b, ln)))
    if not ocr or not needs_ocr(pdf_page.get_text("text", sort=True).strip()) or not _ocr.available():
        return words, False
    return words + _ocr_words(render_for_ocr(pdf_page)), True


def image_words(img) -> list[Word]:
    """Le parole di un'immagine (una scansione salvata come JPG o TIFF) lette dall'OCR come in indicizzazione
    (extract.image): vuoto se Tesseract non c'è o l'immagine è troppo piccola per essere stata letta."""
    from .extract import ocr as _ocr
    from .settings import get_settings

    s = get_settings()
    if min(img.size) < 100 or img.width * img.height < s.ocr_min_image_side_px ** 2 or not _ocr.available():
        return []
    return _ocr_words(img)
