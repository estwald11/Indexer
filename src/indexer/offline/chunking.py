"""Segmentation of extracted pages into chunks with page references.

Ported unchanged in behaviour from archivio-core (``archivio.chunking``, VERSIONE_FRAMMENTI 7), the chunker of Project
Browser: a context line on every chunk that enters both the full-text and the vector surface, spreadsheet/table rows
kept whole with the column header repeated, one chunk per numbered item in specifications and price lists, and mail
bodies without the quoted history. Comments are kept in Italian as in the source, so the two stay diffable."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import PurePath

from .extract import PageText

# Versione del modo in cui nasce la superficie di ricerca di un frammento (divisione, riga di contesto, normalizzazione).
# Va alzata a ogni cambiamento che cambia il testo indicizzato: i documenti scritti con un'altra versione risultano
# "superati" (`db.frammenti_superati`, `archivio stats`) e `archivio rechunk` può rifare solo quelli. Le versioni 1-5
# sono quelle di Project Agent prima del nucleo comune; 6 = archivio-core (11/11/2026), il frammentatore di Project
# Browser: riga di contesto secondo ARCHIVIO_CONTEXT_MODE, una voce numerata per frammento, mail senza la storia citata.
# 7 = tabelle (fogli di calcolo, CSV, tabelle di Word e PowerPoint): una riga resta intera, le righe restano su righe
# separate e ogni frammento dopo il primo ripete la riga d'intestazione delle colonne.
VERSIONE_FRAMMENTI = 7


def impronta_frammenti(s) -> str:
    """Tutto ciò che, se cambia, rende superati i frammenti e i vettori già scritti. Si registra sul documento nella
    stessa transazione che scrive i frammenti (`db.replace_chunks`)."""
    return f"v{VERSIONE_FRAMMENTI}|{s.chunk_chars}/{s.chunk_overlap}/{s.context_mode}"


def normalizza(testo: str) -> str:
    """NFKC: la stessa parola deve diventare la stessa stringa ("à" precomposta o con l'accento combinante, le legature
    dei PDF come "ﬁ"). Serve al risolutore dei rimandi per confrontare letture e fonti (archivio.risolutore)."""
    return unicodedata.normalize("NFKC", testo)


def piega(testo: str) -> str:
    """Forma per i confronti fatti in Python (sovrapposizione lessicale, somiglianze): NFKC e casefold, che a
    differenza di lower() rende uguali "Straße" e "STRASSE"."""
    return normalizza(testo).casefold()


@dataclass
class Chunk:
    index: int
    page_start: int
    page_end: int
    heading: str | None
    content: str


_heading_re = re.compile(r"^(#{1,3}\s+.+|[A-ZÀ-Ü0-9][A-ZÀ-Ü0-9 .,'’\-/]{6,80})$")


def _split_paragraphs(text: str, max_len: int) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out: list[str] = []
    for p in paras:
        if len(p) <= max_len:
            out.append(p)
            continue
        # paragrafo lungo: spezza per frasi/righe, poi per lunghezza
        pieces = re.split(r"(?<=[.;:!?])\s+|\n", p)
        buf = ""
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            if len(buf) + len(piece) + 1 > max_len and buf:
                out.append(buf)
                buf = piece
            else:
                buf = (buf + " " + piece).strip()
            while len(buf) > max_len:
                out.append(buf[:max_len])
                buf = buf[max_len:]
        if buf:
            out.append(buf)
    return out


# --- tabelle: righe intere e l'intestazione delle colonne in ogni frammento ------------------------------------------

SEP_CELLE = " | "              # come gli estrattori scrivono una riga di tabella (extract.office, extract.legacy, HTML)
MIN_RIGHE_TABELLA = 3          # fuori dai fogli di calcolo, tante righe di fila con le celle fanno una tabella
MAX_TESTATA = 300              # un'intestazione più lunga (fogli larghi) si tronca a una cella intera
_NUMERICA = re.compile(r"[\d\s.,:;/\\\-+%€$'’()°x×]*")


def _celle(riga: str, sep: str) -> list[str]:
    return [x.strip() for x in riga.split(sep)]


def _sep_csv(righe: list[str]) -> str:
    prima = next((r for r in righe if r.strip()), "")
    return max(("\t", ";", ",", "|"), key=prima.count) if prima else ","


def _testata(righe: list[str], sep: str) -> int | None:
    """La riga d'intestazione delle colonne fra le prime della tabella: la prima con quasi tutte le colonne piene, di
    sole etichette (non numeri, date o importi) brevi. Un foglio comincia spesso con un titolo in una cella sola
    («COMPUTO METRICO»), che non è l'intestazione; le righe di dati hanno quantità e prezzi."""
    campione = [_celle(r, sep) for r in righe[:15]]
    piene = [[x for x in cc if x] for cc in campione]
    massimo = max((len(p) for p in piene), default=0)
    if massimo < 2:
        return None
    for i, pp in enumerate(piene):
        if len(pp) < max(2, (massimo + 1) // 2) or len(righe) - i <= MIN_RIGHE_TABELLA - 1:
            continue
        if any(len(x) > 60 for x in pp):
            continue
        if sum(not _NUMERICA.fullmatch(x) for x in pp) >= 0.75 * len(pp):
            return i
    return None


def _taglia_testata(riga: str, sep: str) -> str:
    if len(riga) <= MAX_TESTATA:
        return riga
    out = ""
    for x in riga.split(sep):
        if out and len(out) + len(sep) + len(x) > MAX_TESTATA - 4:
            return out + sep + "…"
        out = (out + sep + x) if out else x
    return out[:MAX_TESTATA]


def _righe_tabella(righe: list[str], sep: str, size: int) -> list[tuple[str, str | None, bool]]:
    """Le righe di una tabella come atomi (testo, intestazione, è una riga)."""
    t = _testata(righe, sep)
    testata = _taglia_testata(righe[t], sep) if t is not None else None
    out: list[tuple[str, str | None, bool]] = []
    for i, r in enumerate(righe):
        h = testata if t is not None and i >= t else None
        pezzi = [r] if len(r) <= size else _split_paragraphs(r, size)
        out.extend((x, h, True) for x in pezzi)
    return out


def _atomi(text: str, size: int, tabella: bool = False, sep: str | None = None) -> list[tuple[str, str | None, bool]]:
    """Il testo di una pagina come atomi da impacchettare: (testo, intestazione delle colonne, è una riga di tabella).

    Fuori dalle tabelle gli atomi sono i paragrafi di sempre (`_split_paragraphs`). Le righe di una tabella non si
    fondono in un paragrafo: messe in fila con spazi e tagliate a 800 caratteri perdevano dove finisce una riga, e la
    quantità di una voce finiva nel frammento della voce dopo. Un frammento che comincia a metà tabella non sapeva più
    che cosa fosse la quarta colonna: ora la riga d'intestazione gli viene ripetuta in testa.

    `tabella`: la pagina è un foglio di calcolo o un CSV, tutte le sue righe sono righe di una tabella (anche quelle di
    una cella sola, i titoli dei capitoli); i titoli «## …» scritti dall'estrattore restano paragrafi."""
    if not tabella and SEP_CELLE not in text:
        return [(p, None, False) for p in _split_paragraphs(text, size)]
    sep = sep or SEP_CELLE
    out: list[tuple[str, str | None, bool]] = []
    testo: list[str] = []
    righe: list[str] = []

    def scarica() -> None:
        if righe:
            if tabella or len(righe) >= MIN_RIGHE_TABELLA:
                if testo:
                    out.extend((p, None, False) for p in _split_paragraphs("\n".join(testo), size))
                    testo.clear()
                out.extend(_righe_tabella(righe, sep, size))
            else:
                testo.extend(righe)
            righe.clear()

    for riga in text.split("\n"):
        if tabella:
            di_tabella = bool(riga.strip()) and not riga.startswith("## ")
        else:
            di_tabella = SEP_CELLE in riga
        if di_tabella:
            righe.append(riga.rstrip())
            continue
        scarica()
        testo.append(riga)
    scarica()
    if testo:
        out.extend((p, None, False) for p in _split_paragraphs("\n".join(testo), size))
    return out


def chunk_pages(pages: list[PageText], size: int = 1400, overlap: int = 200, tabella: bool = False,
                sep: str | None = None) -> list[Chunk]:
    """Impacchetta paragrafi in chunk di circa `size` caratteri; i chunk possono attraversare
    pagine brevi; ogni chunk ricorda l'intervallo di pagine e l'ultimo titolo visto.

    Le righe di una tabella restano intere e su righe separate; un frammento che comincia dentro una tabella porta in
    testa la sua riga d'intestazione invece della coda del frammento prima (`_atomi`). `tabella`: le pagine sono fogli
    di calcolo o un CSV (con `sep` il separatore delle celle, se non è quello degli estrattori)."""
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_len = 0
    buf_start = buf_end = None
    heading: str | None = None
    tail = ""

    def flush() -> None:
        nonlocal buf, buf_len, buf_start, buf_end, tail
        if not buf:
            return
        content = "\n".join(buf).strip()
        if content:
            chunks.append(Chunk(len(chunks), buf_start or 1, buf_end or buf_start or 1, heading, content))
            tail = content[-overlap:] if overlap else ""
        buf, buf_len, buf_start, buf_end = [], 0, None, None

    for page in pages:
        for para, testata, di_tabella in _atomi(page.text, size, tabella, sep):
            first_line = para.split("\n", 1)[0].strip()
            if len(first_line) <= 80 and _heading_re.match(first_line):
                heading = first_line.lstrip("# ").strip()
            if buf and buf_len + len(para) + 1 > size:
                flush()
                if di_tabella:
                    # la riga d'intestazione, non un pezzo della riga prima
                    if testata and para != testata:
                        buf.append(testata)
                        buf_len = len(testata) + 1
                elif tail:
                    buf.append("… " + tail)
                    buf_len = len(tail) + 2
            if buf_start is None:
                buf_start = page.page_no
            buf_end = page.page_no
            buf.append(para)
            buf_len += len(para) + 1
    flush()
    return chunks


def _doc_path_bits(rel_path: str) -> list[str]:
    main, _, child = rel_path.partition("!/")
    parts = PurePath(main).parts
    bits = list(parts[:2]) if len(parts) > 2 else (list(parts[:1]) if len(parts) > 1 else [])
    bits.append(parts[-1])
    if child:
        bits.append(PurePath(child).name)
    return bits


def context_header(rel_path: str, heading: str | None = None, mode: str = "full") -> str:
    """Riga di contesto anteposta a ogni chunk. Entra nell'embedding e nel full-text (una sola superficie di
    ricerca: se i due rami indicizzassero stringhe diverse, il contesto renderebbe metà di quanto dovrebbe).

    Il contesto deve essere specifico del chunk, non del documento: la parte identica in tutti i chunk di un file
    non può distinguerne uno dall'altro, mentre allunga il testo (il full-text penalizza la lunghezza) e tira ogni
    vettore verso il centro del documento. Misurato sull'archivio: il vecchio header era identico al 100% tra chunk
    adiacenti e occupava il 13,5% della superficie indicizzata.

    Modalità (ARCHIVIO_CONTEXT_MODE):
      lean (predefinita): nome del file e titolo della sezione di QUESTO chunk -> [file › titolo]
      full: percorso completo, uguale per tutti i chunk del file -> [progetto › cartella › file (› allegato)]
      none: nessuna riga di contesto
    """
    if mode == "none":
        return ""
    bits = _doc_path_bits(rel_path)
    if mode == "full":
        parts = bits
    else:  # lean: soggetto (il file, più l'eventuale allegato) + titolo della sezione
        parts = bits[-2:] if len(bits) > 1 and "!/" in rel_path else bits[-1:]
        if heading and heading.strip() and heading.strip().lower() != parts[-1].strip().lower():
            parts = parts + [heading.strip()[:80]]
    return "[" + " › ".join(parts) + "]"


def chunk_rows(rel_path: str, chunks: list[Chunk], mode: str = "full") -> list[tuple[int, int, int, str | None, str]]:
    """Righe (index, page_start, page_end, heading, content) pronte per il database, con la riga di contesto."""
    return [(c.index, c.page_start, c.page_end, c.heading, superficie(context_header(rel_path, c.heading, mode), c.content))
            for c in chunks]


# --- letture del risolutore dei rimandi -----------------------------------------------------------------------------

LETTURA_APRE = "[letto come: "


def superficie(testa: str, contenuto: str, letture: list[str] | tuple[str, ...] = ()) -> str:
    """Il testo che si indicizza: riga di contesto, letture del risolutore e frammento. Una sola funzione, così il
    full-text e il vettore ricevono la stessa superficie.

    Le letture (`archivio.risolutore`) sono le frasi del frammento che prendono il significato da un altro testo
    («Idem c.s., ma per vuotatoi», «va bene, procediamo con la seconda») riscritte per intero: stanno sulla superficie
    di ricerca come la riga di contesto, una per riga subito sotto, e come la riga di contesto non sono il documento."""
    if not testa:
        return contenuto
    righe = "".join(f"{LETTURA_APRE}{' '.join(l.split())}]\n" for l in letture if l and l.strip())
    return testa + "\n" + righe + contenuto


def parti(content: str) -> tuple[str, list[str], str]:
    """(riga di contesto, letture del risolutore, testo del frammento). Le prime due le abbiamo scritte noi."""
    testa, sep, resto = content.partition("\n")
    if not (sep and testa.startswith("[") and testa.endswith("]")):
        return "", [], content
    letture: list[str] = []
    while resto.startswith(LETTURA_APRE):
        riga, sep, dopo = resto.partition("\n")
        if not riga.endswith("]"):
            break
        letture.append(riga[len(LETTURA_APRE):-1])
        resto = dopo if sep else ""
    return testa, letture, resto


def parte_di_contesto(content: str) -> tuple[str, str]:
    """Separa la riga di contesto (e le letture del risolutore) dal testo del frammento: la riga di contesto è scritta
    da noi e le letture da un modello, mostrarle come se fossero il documento sarebbe una citazione inventata."""
    testa, letture, resto = parti(content)
    if not testa:
        return "", content
    return "\n".join([testa] + [f"{LETTURA_APRE}{l}]" for l in letture]), resto


def senza_letture(content: str) -> str:
    """Il frammento come si mostra: riga di contesto e testo, senza le letture (che viaggiano a parte, con le fonti).
    Una lettura scritta da un modello mostrata come se fosse il documento sarebbe una citazione inventata."""
    testa, letture, resto = parti(content)
    return f"{testa}\n{resto}" if testa and letture else content


# --- mail: la storia citata è contesto, non testo da trovare ------------------------------------------------------

# Dove comincia la storia citata di una risposta o di un inoltro, nelle forme dei client italiani, inglesi e tedeschi
# (libreria di riferimento github.com/estwald11/Indexer, parse_mail._QUOTE_MARKERS, più il tedesco del reparto).
_CITATO_RE = re.compile(
    r"^(?:-{2,}\s*(?:original message|messaggio originale|forwarded message|messaggio inoltrato|"
    r"urspr(?:ü|ue)ngliche nachricht|weitergeleitete nachricht)\s*-{2,}"
    r"|il giorno .{3,80} ha scritto:?"
    r"|on .{3,80} wrote:?"
    r"|am .{3,80} schrieb .{0,80}:?"
    r"|(?:da|from|von):\s.+\n(?:inviato|sent|data|date|gesendet):\s.+)",
    re.I | re.M,
)
_FINE_TESTATA_RE = re.compile(r"^Oggetto:.*$", re.M)


def separa_citato(testo: str) -> tuple[list[tuple[int, int, bool]], int | None]:
    """Il testo di una mail come intervalli (inizio, fine, citato) e l'inizio della storia citata (None se non c'è).

    «Va bene, procediamo con la seconda» vuol dire la seconda delle opzioni del messaggio a cui risponde, e non ne dice
    niente. La storia sotto la risposta non entra nei frammenti — altrimenti ogni messaggio di un filone troverebbe
    tutte le domande che trova il primo — ma resta nella pagina, e il risolutore la legge. Le righe «>» dentro il testo
    proprio sono citazioni in linea, trattate allo stesso modo. Un inoltro senza niente di proprio sopra la storia è
    tutto del mittente: è quello che voleva mandare. La testata scritta dall'estrattore (Da/A/Data/Oggetto) non è mai
    storia."""
    m_testa = _FINE_TESTATA_RE.search(testo)
    corpo = m_testa.end() if m_testa else 0
    m = _CITATO_RE.search(testo, corpo)
    storia = m.start() if m else None
    fine_proprio = storia if storia is not None else len(testo)
    intervalli: list[tuple[int, int, bool]] = []
    pos = 0
    for riga in re.finditer(r"[^\n]*\n?", testo[:fine_proprio]):
        if not riga.group(0):
            break
        citata = pos >= corpo and riga.group(0).lstrip().startswith(">")
        s, e = riga.start(), riga.end()
        if intervalli and intervalli[-1][2] == citata:
            intervalli[-1] = (intervalli[-1][0], e, citata)
        else:
            intervalli.append((s, e, citata))
        pos = e
    proprio = "".join(testo[s:e] for s, e, c in intervalli if not c)
    if not proprio[corpo:].strip() and (storia is not None or any(c for *_, c in intervalli)):
        return [(0, len(testo), False)], None   # inoltro nudo: tutto del mittente
    if storia is not None:
        intervalli.append((storia, len(testo), True))
    return intervalli, storia


def testo_proprio(testo: str) -> str:
    """Il testo di una mail senza la storia citata né le righe «>»: quello che entra nei frammenti."""
    intervalli, _ = separa_citato(testo)
    return "".join(testo[s:e] for s, e, c in intervalli if not c).rstrip()


# --- voci numerate: capitolati, elenchi prezzi, computi -------------------------------------------------------------

# Un codice di voce all'inizio della riga: tre o più livelli (03.02.002, 13.01.11.05*.a, B.72.14.0013, 13E.201.01) o una
# lettera e due (A.1C.4), anche dopo «Pos.», «Art.», «Voce», «Nr.» — non una data né un importo con i separatori delle
# migliaia, che hanno la stessa forma. Dalla libreria di riferimento (segment.DEFAULT_ITEM_PATTERN).
VOCE_RE = re.compile(
    r"^[ \t]*(?:(?i:pos|art|voce|nr)\.?[ \t]*)?"
    r"(?!\d{1,2}\.\d{1,2}\.(?:19|20)\d\d\b)"
    r"(?!\d{1,3}(?:\.\d{3})+(?:,\d+)?(?![\w.]))"
    r"(?:(?:[A-Z]{1,3}\.?)?\d{1,3}[A-Z]?(?:\.\d{1,4}[A-Za-z]?){2,5}\*?(?:\.[a-z0-9]{1,2})?"
    r"|[A-Z]\.\d{1,3}[A-Z]?(?:\.\d{1,3}[A-Z]?){1,3})"
    r"[.):]?(?=[ \t]|$)"
)
# Una riga di capitolo per i testi senza titoli (lo strato di testo di un PDF): un codice di uno o due livelli facoltativo,
# poi un titolo in maiuscolo. Senza codice, dentro una voce, è parte della voce: una marca in maiuscolo su una riga sua
# non apre un capitolo.
CAPITOLO_RE = re.compile(r"^[ \t]*(?P<code>\d{1,3}(?:\.\d{1,3})?)?[ \t.)\-]*(?P<title>[^\W\d_][^\n]{2,118}?)[ \t]*$")
_PAROLA_TITOLO = re.compile(r"[^\W\d_]{4,}")
MIN_VOCI = 3
# i fogli di calcolo sono tabelle: righe già brevi e già separate, nessuna voce da isolare (come le tabelle nella libreria)
ESTENSIONI_TABELLA = {".xlsx", ".xlsm", ".xls", ".csv", ".tsv", ".ods"}
# testo semplice con le celle separate da un carattere (non " | " come le scrivono gli estrattori)
ESTENSIONI_CSV = {".csv", ".tsv"}


def _capitolo(riga: str) -> tuple[str, bool] | None:
    """(titolo, ha un codice) se la riga è un titolo di capitolo: tutto in maiuscolo, una parola di almeno 4 lettere."""
    m = CAPITOLO_RE.match(riga)
    if not m:
        return None
    lettere = [c for c in m.group("title") if c.isalpha()]
    if len(lettere) < 6 or any(c.islower() for c in lettere) or not _PAROLA_TITOLO.search(m.group("title")):
        return None
    return riga.strip(), bool(m.group("code"))


def _apre_voce(riga: str) -> bool:
    return " | " not in riga and bool(VOCE_RE.match(riga))


def chunk_voci(pages: list[PageText], size: int = 800, overlap: int = 120, min_voci: int = MIN_VOCI) -> list[Chunk] | None:
    """Un frammento per voce numerata, per quanto corta; None se il documento non è un elenco di voci.

    Un capitolato, un elenco prezzi, un computo sono fatti di voci, e una domanda riguarda una voce. Riempiti fino alla
    dimensione, i frammenti mettevano una voce con altre sei, e una domanda su di essa riceveva i primi 800 caratteri di
    quella che veniva prima. Qui un codice all'inizio di una riga apre una voce, che va fino alla voce dopo, a un titolo
    o a un capitolo — anche attraverso le pagine. Le voci non si fondono mai: «Idem, diametro 26x3 mm» è una voce, e
    darle le parole per essere trovata è il lavoro del risolutore (`archivio.risolutore`). Una voce troppo lunga si
    spezza fra le frasi e i pezzi dopo il primo portano come titolo la sua prima frase. Il testo fra i capitoli e le voci
    si frammenta come sempre. Con meno di `min_voci` voci non è un elenco: None, e il documento si frammenta come gli
    altri. Dalla libreria di riferimento (segmentatore `items`, 26/09/2026), via Project Agent."""
    righe = [(p.page_no, r) for p in pages for r in normalizza(p.text).split("\n")]
    if sum(1 for _, r in righe if _apre_voce(r)) < min_voci:
        return None
    pezzi: list[tuple[str, str | None, list[tuple[int, str]]]] = []   # (voce | testo, capitolo, righe)
    capitolo: str | None = None
    cur: list = []

    def chiudi() -> None:
        if cur and any(r.strip() for _, r in cur[2]):
            pezzi.append((cur[0], cur[1], cur[2]))
        cur.clear()

    for pagina, riga in righe:
        if _apre_voce(riga):
            chiudi()
            cur.extend(("voce", capitolo, [(pagina, riga)]))
            continue
        titolo_md = re.match(r"^#{1,3}\s+(.+)$", riga.strip())
        cap = _capitolo(riga) if not titolo_md else (titolo_md.group(1).strip(), True)
        if cap is not None and (cap[1] or not cur or cur[0] != "voce"):
            chiudi()
            capitolo = cap[0]
            continue
        if not cur:
            cur.extend(("testo", capitolo, []))
        cur[2].append((pagina, riga))
    chiudi()

    chunks: list[Chunk] = []
    for tipo, cap, rr in pezzi:
        if tipo == "testo":
            per_pagina: dict[int, list[str]] = {}
            for pagina, riga in rr:
                per_pagina.setdefault(pagina, []).append(riga)
            for c in chunk_pages([PageText(p, "\n".join(t)) for p, t in per_pagina.items()], size, overlap):
                chunks.append(Chunk(len(chunks), c.page_start, c.page_end, c.heading or cap, c.content))
            continue
        testo = "\n".join(r for _, r in rr).strip()
        p0, p1 = rr[0][0], rr[-1][0]
        if len(testo) <= size:
            chunks.append(Chunk(len(chunks), p0, p1, cap, testo))
            continue
        # la sua prima frase: "03.02.001 Telaio per lavabo."
        testa = re.split(r"(?<=[.!?])\s+", testo.split("\n", 1)[0].strip(), maxsplit=1)[0][:120]
        for n, pezzo in enumerate(_split_paragraphs(testo, size)):
            chunks.append(Chunk(len(chunks), p0, p1, cap if n == 0 else testa, pezzo))
    return chunks


def chunk_documento(pages: list[PageText], size: int = 800, overlap: int = 120, kind: str | None = None,
                    ext: str | None = None) -> list[Chunk]:
    """I frammenti di un documento: la mail senza la storia citata, un elenco di voci una voce per frammento, il resto
    per paragrafi (`chunk_pages`). L'unico punto d'ingresso per indicizzatore e rechunk, così i due non divergono."""
    if kind == "mail":
        pages = [PageText(p.page_no, testo_proprio(p.text), p.ocr, p.ocr_conf) for p in pages]
    ext = (ext or "").lower()
    if ext in ESTENSIONI_TABELLA:
        sep = _sep_csv([r for p in pages for r in p.text.split("\n", 3)[:3]]) if ext in ESTENSIONI_CSV else None
        return chunk_pages(pages, size, overlap, tabella=True, sep=sep)
    voci = chunk_voci(pages, size, overlap)
    if voci is not None:
        return voci
    return chunk_pages(pages, size, overlap)
