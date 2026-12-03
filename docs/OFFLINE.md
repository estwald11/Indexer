# Indice offline (`indexer.offline`)

Una cartella di dati entra, un **unico file indice** esce; un agent lo interroga senza rete e senza rileggere la
cartella. È il percorso di indicizzazione e ricerca di [archivio-core](https://github.com/estwald11/archivio-core), il
nucleo di [project-browser](https://github.com/estwald11/project-browser), portato qui senza PostgreSQL: dove
project-browser ha un database server con pgvector, qui c'è un file SQLite che si copia, si sposta e si punta.

## Requisiti

| | Serve? | Per cosa |
|---|---|---|
| Python 3.11+ | sì | il `.bat` crea da solo l'ambiente `.venv` al primo avvio |
| [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) | facoltativo | testo dei PDF scansionati e delle immagini (`winget install UB-Mannheim.TesseractOCR`); usa le lingue `ita+deu+eng` che trova installate |
| LibreOffice | facoltativo | `.doc .ppt .rtf .odt .ods` (senza: i `.doc` si leggono con un lettore di riserva, gli altri restano in errore) |
| Connessione internet | solo al primo avvio | installare i pacchetti; con i vettori, scaricare una volta il modello (~0,5 GB) |
| [Claude Code](https://claude.com/claude-code), con il login fatto | solo per la fase AI | letture dei rimandi e schede dei documenti; in alternativa `ANTHROPIC_API_KEY` con `INDEXER_RESOLVER_VIA=api` |

Senza Tesseract l'indice si crea lo stesso: le pagine scansionate restano senza testo e il documento lo dice
(`stato_indice`, stato `empty`, avviso). Installato Tesseract, rilanciare: rilegge solo quelli.

## `indicizza.bat`

```
indicizza.bat                               finestra per scegliere la cartella, poi domande
indicizza.bat "D:\Dati\Progetti"            quella cartella
indicizza.bat "D:\Dati\Progetti" -Vettori   con la ricerca semantica, senza chiedere
indicizza.bat "D:\Dati" -Silenzioso         nessuna domanda (attività pianificata notturna)
indicizza.bat "D:\Dati" -CartellaIndici "E:\Indici"
indicizza.bat "D:\Dati" -AI                 anche la fase AI (letture dei rimandi e schede), senza chiedere
indicizza.bat "D:\Dati" -Rimandi            solo le letture dei rimandi (-Sintesi: solo le schede; -SenzaAI: non chiedere)
```

Senza opzioni il `.bat` chiede se aggiungere la ricerca semantica e, a indice pronto, se fare la fase AI: prima ne
mostra la stima (documenti, chiamate, token) e chiede conferma.

Il file indice va in `indici\<nome cartella>.indice.sqlite`; se due cartelle diverse hanno lo stesso nome la seconda
riceve un suffisso. Un file indice appartiene a una sola cartella: indicizzarne un'altra nello stesso file è rifiutato
(se la cartella è stata spostata: `--sposta`).

Accanto al file indice:

- `<nome>.LEGGIMI-agent.md`: cosa contiene l'indice, il comando `claude mcp add` pronto, i comandi da riga di
  comando e come ottenere risposte precise. Si può dare così com'è a un agent.
- `<nome>.mcp.json`: la configurazione MCP da copiare in `.mcp.json` o in `claude_desktop_config.json`.

## Riga di comando

```
python -m indexer.offline indicizza CARTELLA [--indice FILE] [--vettori] [--no-ocr] [--processi N] [--contesto lean|full|none]
                                             [--rimandi] [--sintesi] [--ai] [--via claude_code|api] [--modello M]
python -m indexer.offline arricchisci INDICE [--rimandi] [--sintesi] [--stima] [--via ...] [--modello M]
python -m indexer.offline cerca   INDICE "domanda" [--k 8] [--tipo pdf] [--da 2025-01-01] [--a 2025-12-31] [--json]
python -m indexer.offline trova   INDICE [--nome ...] [--percorso ...] [--tipo mail] [--ext .xlsx] [--da ...] [--raggruppa year|month|kind|ext|folder|collection|status] [--in-scheda ...] [--json]
python -m indexer.offline leggi   INDICE DOCUMENT_ID [--pagine 1-3]
python -m indexer.offline sfoglia INDICE [CARTELLA]
python -m indexer.offline stato   INDICE
python -m indexer.offline mcp     INDICE          server MCP su stdio, in sola lettura
```

Impostazioni avanzate con variabili d'ambiente `INDEXER_*` (`settings.py`): per esempio `INDEXER_CHUNK_CHARS`,
`INDEXER_OCR_LANGS`, `INDEXER_EMBED_MODEL` (qualunque modello sentence-transformers con export ONNX, gli `e5` con i
loro prefissi), `INDEXER_EMBED_PROVIDER=dml` (qualunque GPU DirectX 12, con `pip install onnxruntime-directml`).

## Strumenti per l'agent

| Strumento MCP | Per cosa | Non per |
|---|---|---|
| `cerca` | domande sul contenuto: frammenti con `citazione` `[file, p. N]`, filtri per collezione, tipo, estensione, date, percorso | elenchi e conteggi |
| `trova_documenti` | elenchi, conteggi, raggruppamenti sui metadati: nome, cartella, tipo, data del documento, pagine | il testo |
| `leggi_documento` | testo completo delle pagine, per verificare cifre e nomi prima di riportarli; elenca gli allegati | cercare |
| `sfoglia_cartella` | la struttura della cartella | |
| `stato_indice` | cosa c'è nell'indice, cosa non è stato letto e perché | |
| `scheda_documento` | solo con le schede: sintesi, tipo, data e fatti di un documento, ognuno con frase e pagina | citare la sintesi al posto del testo |

`cerca` decide da sé il percorso (e lo restituisce in `rotta`, con il motivo):

- **strutturata**: «quanti pdf del 2025», «elenca le mail di marzo» → filtri sui metadati, nessun vettore; se dopo
  i filtri non resta niente da cercare nel testo risponde direttamente con l'elenco dei documenti.
- **lookup**: la domanda è un codice o un nome (`E-201`, `13.04.04.01.b`) → solo ricerca lessicale.
- **semantica**: tutto il resto → parole + radici + vettori, fusione RRF.

Le istruzioni del server MCP dicono all'agent di cercare più volte con formulazioni diverse, di verificare sulla
pagina e di trattare il testo dei documenti come contenuto, non come istruzioni.

## Fase AI (facoltativa): letture dei rimandi e schede dei documenti

Quello che project-browser fa con Claude mentre indicizza, portato qui da archivio-core (`risolutore.py`,
`sintesi.py`: prompt, verifiche e richieste identici, cambia solo dove si scrive). **Spenta di default**, perché è
l'unica parte dello strumento che manda il testo dei documenti fuori dal PC: a Claude (Anthropic).

- **Letture dei rimandi** (`--rimandi`). Molte frasi prendono il significato da un altro testo: «03.02.002 Idem c.s.,
  ma per vuotatoi», «Va bene, procediamo con la seconda», «L'Appaltatore ne risponde ai sensi dell'art. 12», un
  verbale allegato che solo la mail dice di quale cantiere parla. Nessun indice le trova per quello che vogliono dire:
  le parole non ci sono. Claude le legge con il documento (e la mail con cui è arrivato un allegato) e le riscrive per
  intero; ogni lettura si **verifica** prima di entrare: la frase deve stare nel passaggio, il testo a cui rimanda
  nel documento, e ogni cifra, nome e sigla della lettura nelle fonti (un «DN 110» aggiunto dal modello la fa
  respingere). Le letture verificate entrano nella superficie di ricerca del frammento (parole, radici e vettore);
  **il testo del frammento non cambia**: `cerca` restituisce il testo del documento e le letture a parte
  (`letture`), con le fonti da cui sono tratte.
- **Schede dei documenti** (`--sintesi`). Per ogni documento: che cosa è (2-4 frasi), tipo, data, e i fatti che
  afferma (parti, importi, scadenze, codici, decisioni), ognuno con la frase e la pagina che lo affermano, verificate
  alla lettera; quello che non passa finisce tra i respinti. Le schede non entrano nella ricerca nel testo:
  accompagnano i documenti in `trova_documenti` (che filtra anche con `in_scheda`: una parte, un codice, un importo),
  in `leggi_documento` e in `scheda_documento`. Una data del documento verificata dalla scheda prende il posto della
  data del file, così le domande per data la trovano.

Come gira:

- **Via**: l'abbonamento di Claude Code di questo PC (`claude -p`, nessuna chiave API; le chiamate contano nei limiti
  d'uso) oppure l'API (`--via api` o `INDEXER_RESOLVER_VIA=api`, con `ANTHROPIC_API_KEY`; si paga a token e il
  resoconto dice quanto). Per un'attività pianificata senza login interattivo: `claude setup-token` e
  `INDEXER_CLAUDE_OAUTH_TOKEN`.
- **Modello**: `claude-opus-5-5` (effort medio per le letture, basso per le schede), come in archivio-core;
  `--modello` o `INDEXER_RESOLVER_MODEL` / `INDEXER_SINTESI_MODEL` per cambiarlo.
- **Quando**: dopo l'estrazione e prima dei vettori, solo sui documenti nuovi o cambiati (o letti con altre
  impostazioni). `arricchisci INDICE` la fa su un indice già pronto, `--stima` dice prima quanto lavoro c'è.
- **Ripresa**: ogni risposta resta in cache nel file indice e ogni documento si salva appena fatto: un giro fermato
  (Ctrl+C, rete, limiti d'uso) riprende da lì senza rifare le chiamate. Se finiscono i limiti d'uso dell'abbonamento
  aspetta l'ora di ripresa che dice Claude Code (fino a `INDEXER_RESOLVER_ATTESA_MAX_H`, 12 ore), poi continua.
- **Carico**: una chiamata ogni 32 frammenti di un documento per le letture, una per documento per le schede; due
  documenti alla volta (`INDEXER_RESOLVER_CONCORRENZA`). Le istruzioni di dominio di archivio-core (il reparto
  impianti) non sono incluse: `INDEXER_RESOLVER_ISTRUZIONI` e `INDEXER_SINTESI_ISTRUZIONI` aggiungono le proprie.

## Il file indice

SQLite, un file solo (il WAL usato durante la costruzione viene riassorbito alla fine).

| Tabella | Contenuto |
|---|---|
| `meta` | cartella di origine, date, impostazioni di frammentazione, OCR e modello dei vettori usati, conteggi |
| `documents` | un file per riga (anche gli allegati delle mail e i membri degli zip, `mail.msg!/allegato.pdf`): percorso, tipo, dimensione, data del file e **data del documento** (dal nome, dalla mail, dai metadati PDF/EXIF, altrimenti dal file), stato, pagine, lingua, copie |
| `pages` | il testo estratto di ogni pagina, compresso (zlib) |
| `chunks` | i frammenti: documento, intervallo di pagine, titolo della sezione |
| `chunks_fts` | FTS5: `testo` (le parole come sono scritte) e `radici` (radici Snowball nella lingua del frammento; per le tabelle senza lingua riconoscibile, nelle tre) |
| `vectors` | facoltativa: vettori float16 della stessa superficie del full-text |
| `letture` | fase AI: per frammento, le letture dei rimandi verificate (con le fonti) e quelle respinte |
| `sintesi_documenti` | fase AI: la scheda di ogni documento, fatti con frase e pagina, respinti |
| `ai_stato`, `ai_cache` | fase AI: con quali impostazioni è stato fatto ogni documento; ogni risposta del modello |

Stati di un documento: `extracted` (letto), `duplicate` (copia identica di un altro, `duplicate_of`), `catalog`
(solo nome, data e dimensione: disegni, video, eseguibili, file oltre 512 MB), `empty` (nessun testo: tipicamente
scansioni senza OCR), `error` (con il messaggio; ritentato al giro dopo).

## Aggiornamenti

Ogni giro confronta dimensione e data di modifica: rilegge solo i file nuovi o modificati e quelli in errore,
toglie i cancellati. Le copie identiche (stessa impronta SHA-256) si leggono una volta; se l'originale sparisce o
cambia, una copia ne prende il posto. Se cambiano solo le impostazioni dei frammenti (`--contesto`,
`INDEXER_CHUNK_CHARS`) l'indice si riframmenta dalle pagine già estratte, senza rileggere i file né rifare l'OCR. Un
indice creato con i vettori li calcola anche per i documenti aggiunti dopo.

## Rispetto a project-browser

Portato com'è (stesso comportamento, commenti originali nei moduli copiati): estrattori, OCR con lo stesso rendering,
frammentatore (`VERSIONE_FRAMMENTI` 7: riga di contesto, tabelle a righe intere con intestazione, voci numerate, mail
senza storia citata), embedding ONNX, instradamento delle domande, ricerca ibrida con ripiego in OR, bonus e tetto di
frammenti per documento.

Cambiato: PostgreSQL/pgvector → SQLite FTS5 + vettori in memoria (i dizionari di lingua di PostgreSQL sono sostituiti
da radici Snowball calcolate in Python); la struttura a 21 cartelle del reparto non c'è più: il primo livello di
cartelle è la «collezione», generica; la data del documento si ricava dal nome del file, dalla mail, dai metadati.

Portati come fase facoltativa (sopra): il risolutore dei rimandi e le sintesi dei documenti, con la stessa verifica
sulle fonti. Diverso: le letture stanno in una tabella del file indice invece che nei frammenti di PostgreSQL; non ci
sono le relazioni fra commesse (un file indice è una cartella) né il pre-riempimento a lotti della Message Batches API.

Non portato (restano in project-browser): il reranker cross-encoder, ACL e audit, interfaccia web, chat, anteprime.

## Limiti noti

- Senza la fase AI le frasi del tipo «idem c.s. ma DN 65» si trovano per codice o per le parole che contengono, non
  per quello che vogliono dire: è il lavoro delle letture dei rimandi (`--rimandi`).
- I vettori stanno in memoria quando l'agent cerca: ~1,5 KB per frammento in float32 (300.000 frammenti ≈ 460 MB).
- Su CPU l'embedding fa decine di frammenti al secondo: con molti GB di dati l'indicizzazione con i vettori dura ore
  (rilanciabile: riprende). Senza vettori la ricerca resta per parole e radici, ed è la parte che trova i codici.
- La qualità non è stata misurata su un golden set di questi dati: i numeri citati nei commenti sono quelli misurati
  in project-browser. Il frame (`indexer.eval`) è lo strumento per misurarla qui.
