# indexer

**Uno strumento di indicizzazione plug and play: si sceglie una cartella con una grossa mole di dati e si ottiene
un unico file indice offline, che gli agent (Claude Code, Claude Desktop o qualunque client MCP) usano per trovare
informazioni in modo veloce e preciso, con la fonte citata.**

```
 cartella di dati  ──▶  indicizza.bat  ──▶  indici\<cartella>.indice.sqlite  ──▶  agent (MCP o riga di comando)
 PDF, scansioni,        (doppio clic,        un solo file: testo delle pagine,     cerca · trova_documenti ·
 Office, mail, zip...    sceglie la cartella) frammenti cercabili, metadati         leggi_documento · sfoglia
```

## Uso in tre passi

1. **Doppio clic su `indicizza.bat`** (o trascinare una cartella sull'icona) e scegliere la cartella. Al primo avvio
   prepara da solo l'ambiente Python; serve solo Python 3.11+ installato.
2. Alla fine trova in `indici\` il **file indice** (`<nome>.indice.sqlite`) e accanto `<nome>.LEGGIMI-agent.md`, con
   il comando pronto per collegarlo all'agent. Se Claude Code è installato, il `.bat` si offre di collegarlo da solo.
3. **L'agent interroga l'indice** con gli strumenti MCP `cerca`, `trova_documenti`, `leggi_documento`,
   `sfoglia_cartella`, `stato_indice`:

   ```
   claude mcp add indice-progetti -- "<cartella indexer>\.venv\Scripts\python.exe" -m indexer.offline mcp "<file indice>"
   ```

Rilanciare il `.bat` sulla stessa cartella **aggiorna** l'indice: rilegge solo i file nuovi o modificati e toglie
quelli cancellati. Un'indicizzazione interrotta riprende da dove era arrivata.

## Cosa fa, e perché le risposte sono precise

Il meccanismo è quello di [project-browser](https://github.com/estwald11/project-browser) (il nucleo
[archivio-core](https://github.com/estwald11/archivio-core)), portato qui senza database server:

- **Legge tutto**: PDF (testo nativo, e OCR delle pagine scansionate se è installato Tesseract), Word/Excel/PowerPoint
  anche nei formati vecchi, mail `.msg`/`.eml` con gli allegati, zip, testo, CSV, HTML. Disegni e video restano a
  catalogo (nome, data, dimensione). Le copie identiche di un file si leggono una volta sola.
- **Frammenti che si portano dietro il contesto**: ogni frammento ha in testa il file e la sezione a cui appartiene;
  le righe delle tabelle restano intere con l'intestazione delle colonne ripetuta; capitolati ed elenchi prezzi danno
  un frammento per voce; dalle mail si toglie la storia citata.
- **Ricerca ibrida**: parole esatte e codici (`E-201`, `13.04.04.01.b`) + radici in italiano, tedesco e inglese
  (SQLite FTS5) + facoltativamente **significato** con vettori semantici locali (modello multilingue, nessun dato
  esce dal PC), fusi con RRF.
- **Instradamento delle domande**: «quanti pdf del 2025», «l'ultimo verbale», «i file di marzo» non sono domande
  per una ricerca nel testo: vanno ai metadati (data del documento, tipo, cartella, pagine).
- **Citazioni verificabili**: ogni risultato porta `[file, p. N]` e l'agent può rileggere la pagina intera.

Opzioni (vettori semantici, OCR, cartella degli indici, uso da riga di comando, formato del file indice):
[`docs/OFFLINE.md`](docs/OFFLINE.md).

---

## Il frame di indicizzazione

Sotto lo strumento c'è il frame su cui le scelte vengono misurate (in inglese, come il codice).

A document indexing and retrieval frame. Eight stages, each an interface with a
stated contract; every concrete choice behind a registry and named from a config
file.

It is built on the assumption that **every implementation in it will be replaced
at least once**. What is meant to survive is the shape: the stage boundaries, the
types that cross them, the content-addressed caching underneath them, and the
evaluation harness that decides whether a replacement was an improvement.

```
parse -> segment -> enrich -> index      (ingestion, paid once)
route -> retrieve -> fuse -> rerank      (query, paid forever)
```

## Status

Contracts, reference implementations and the evaluation harness are in. Every
stage has at least two implementations selected by config; nothing in the frame
names one.

| | |
|---|---|
| `src/indexer/core/` | The eight stage protocols and the types that cross them. Dependency-free. |
| `src/indexer/config/` | Config schema, overlays, interpolation, two-phase validation. |
| `src/indexer/pipeline/` | Ingestion and query orchestrators. Where the contracts are enforced. |
| `src/indexer/impls/` | Reference implementations, two or more per stage. |
| `src/indexer/impls/embed.py` | The embedder seam: hashing, LSA, and a neural bi-encoder behind one store. |
| `src/indexer/eval/` | Golden-set format, metrics, bootstrappers, ablation runner, contract checks. |
| `src/indexer/offline/` | The plug-and-play tool: folder in, one SQLite index file out, MCP server for agents. |
| `indicizza.bat` | Windows entry point of the tool (folder picker, first-run setup). |
| `configs/reference.yaml` | The deliberately simple path. Runs offline, no credentials. |
| `configs/full.yaml` | Production-shaped choices, as an overlay — to show it is only config. |
| `configs/pypi-docs.yaml` | The ablation corpus and its eight-arm ladder. |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Which invariant drove which contract, and what implementing it changed. |
| [`docs/ABLATION.md`](docs/ABLATION.md) | The ablation report on a real corpus, and what it does and does not establish. |
| [`docs/REVIEW.md`](docs/REVIEW.md) | Decisions taken, and the environment constraints on the report. |

```
                     ingestion (paid once)
   corpus ──▶ parse ──▶ segment ──▶ enrich ──▶ index
                 │          │          │          │
             ParsedDoc    Unit    EnrichedUnit   ...indexes
                                                    │
   query ──▶ route ──▶ retrieve ──▶ fuse ──▶ rerank ┘
                          query (paid forever)
```

## Quick start

```bash
uv venv && uv pip install -e ".[dev,fast]"
python scripts/fetch_corpus.py                        # 686 docs from 50 PyPI packages
python -m indexer.config.check configs/pypi-docs.yaml # validate without importing impls
python scripts/run_ablation.py configs/pypi-docs.yaml # build, bootstrap, ablate, report
```

Everything runs offline: no API keys, no model downloads. See
[`docs/REVIEW.md`](docs/REVIEW.md) for what that costs — in short, the reference
dense index is a hashing trick rather than a semantic model, so absolute numbers
from it are not comparable to published figures. The deltas are the point.

The dense index has three embedders behind one store, which is the seam a real
model drops into:

| `impl` | What it is | Needs |
|---|---|---|
| `hash_embedding` | Hashing trick. Fixed projection, offline, the CI default. | — |
| `svd_embedding` | LSA: TF-IDF then truncated SVD. *Fitted* on the corpus, still offline. | `[dense-svd]` |
| `sentence_transformer` | A real bi-encoder (BGE/E5/MiniLM). The production choice. | `[dense-sentence-transformer]` |

Swapping the first for the second cut dense-only retrieval failures by 61% with
nothing else changed — see [the embedder section](docs/ABLATION.md#the-embedder-measured)
for what that does and does not establish.

### What a golden set can measure

Every generated item records `lexical_overlap`: how much of the query is lifted
verbatim from the passage it is looking for. Report it beside any retrieval
number, because near 1.0 a set scores a word matcher on exactly what it does and
contains few items that *require* matching meaning — which caps every dense arm
evaluated against it, a neural bi-encoder included. The shipped PyPI set sits at
0.75, and its detail terms at 0.91.

| `impl` | What it generates | Needs |
|---|---|---|
| `heuristic` | Subject + detail terms lifted from the unit. Offline, the CI default. | — |
| `llm_bootstrap` | The same items rewritten as questions that avoid the passage's wording. | `anthropic` |

Surface transforms were tried first as a free substitute and measured: they make
every arm worse without changing their order. The table is in
[`docs/ABLATION.md`](docs/ABLATION.md#paraphrasing-the-set-what-was-tried-and-what-it-cost).

## The six invariants

These are evidence-backed, and they shape the frame rather than sitting in a
doc. `ARCHITECTURE.md` traces each one to the contract it forced.

1. **Retrieval is the bottleneck, not generation.** Retrieval failures drive
   11–46% of end-to-end errors; utilisation failures stay at 4–8%. Precision@5
   predicts answer accuracy at r=0.98.
2. **Ingestion cost is paid once, query cost forever.** Push work upstream.
3. **Chunks must carry their context.** A 50–100 token summary prepended before
   both embedding and lexical indexing: 5.7% → 2.9% top-20 retrieval failure.
   Reranking: → 1.9%.
4. **Hybrid beats either half.** Dense plus sparse, fused, then reranked.
5. **Structured, numeric and temporal questions must never reach vector search.**
6. **Nothing is optimized without a before/after number.**

## Reading order

Start with `ARCHITECTURE.md`. Then `src/indexer/core/stages.py`, which is the
whole frame: eight protocols, each stating its input and output, what it may
assume, what it must preserve, and what its minimal implementation looks like.

## Development

```bash
pytest                       # contracts, config, pipeline, durability, embedders,
                             # golden sets, SQL conformance, layering
ruff check src tests scripts && mypy   # lint and strict types
```

Three layering rules are enforced by tests rather than convention:
`indexer.core` imports nothing third-party and names no implementation, and
`indexer.eval` depends on no implementation — so the harness can evaluate a
system this library did not build.

## Out of scope

No UI, no agent framework, no vendor coupling, no distributed indexing, no
quantization. Each has a documented seam in `ARCHITECTURE.md` under
[Seams](ARCHITECTURE.md#seams-left-open).
