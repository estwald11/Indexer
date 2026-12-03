"""Command line of the offline index: ``python -m indexer.offline <command> ...``.

    indicizza CARTELLA [--indice FILE] [--vettori] [--no-ocr]   build or update the index file
              [--escludi PERCORSO ...]                          ... leaving out files or folders of CARTELLA
              [--rimandi] [--sintesi] [--ai]                    ... with the AI phase (Claude; text leaves the PC)
    arricchisci INDICE [--rimandi] [--sintesi] [--stima]         the AI phase alone, on an existing index file
    cerca     INDICE "domanda" [--k 8] [--json]                  hybrid search
    trova     INDICE [--nome ...] [--tipo pdf] [--da 2025-01-01] [--raggruppa year]
    leggi     INDICE DOCUMENT_ID [--pagine 1-3]
    sfoglia   INDICE [CARTELLA]
    stato     INDICE
    mcp       INDICE                                            MCP server on stdio, for agents
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from .settings import Settings, set_settings

AGENT_GUIDE = """# Indice offline: {name}

File indice: `{index}`
Cartella indicizzata: `{root}`
Aggiornato: {updated} — {docs} documenti, {chunks} frammenti{vectors}.

Questo file è un indice SQLite autosufficiente della cartella: testo di ogni pagina, frammenti cercabili (parole e
radici in italiano, tedesco, inglese{vec_note}) e metadati di ogni file (percorso, tipo, data del documento, pagine).
Si interroga senza rete e senza leggere la cartella originale.

## Uso da un agent (consigliato: server MCP)

Claude Code, nella cartella di lavoro dell'agent:

```
claude mcp add indice-{slug} -- "{python}" -m indexer.offline mcp "{index}"
```

oppure in `.mcp.json` / `claude_desktop_config.json`:

```json
{mcp_json}
```

Strumenti: `cerca` (ricerca nel testo, con citazioni `[file, p. N]`), `trova_documenti` (elenchi, conteggi, date,
tipi: i metadati), `leggi_documento` (testo completo delle pagine, per verificare), `sfoglia_cartella`,
`stato_indice`{ai_tools}.
{ai_note}
## Uso da riga di comando (JSON su stdout)

```
"{python}" -m indexer.offline cerca "{index}" "domanda in linguaggio naturale" --json
"{python}" -m indexer.offline trova "{index}" --nome "verbale" --da 2025-01-01 --json
"{python}" -m indexer.offline leggi "{index}" 123 --pagine 2-3 --json
"{python}" -m indexer.offline stato "{index}"
```

## Come ottenere risposte precise

1. Domande sul contenuto: `cerca`, anche più volte con formulazioni diverse (sinonimi, termine tecnico, lingua del
   documento). Citare sempre la `citazione` del frammento usato.
2. Cifre, date e nomi: verificarli sulla pagina con `leggi_documento` prima di riportarli.
3. Elenchi e conteggi ("quanti", "quali file", "l'ultimo", "di marzo 2025"): `trova_documenti`, mai `cerca`.
4. Per aggiornare l'indice dopo modifiche alla cartella: rilanciare `indicizza.bat` sulla stessa cartella (rilegge
   solo i file nuovi o cambiati).
"""


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "indice"


def write_agent_guide(index: Path) -> Path:
    from . import store

    conn = store.connect(index)
    try:
        root = store.get_meta(conn, "root")
        counts = store.get_meta(conn, "counts") or {}
        updated = store.get_meta(conn, "updated_at")
        vmodel = store.get_meta(conn, "vectors_model")
        n_let = conn.execute("SELECT count(*) FROM letture").fetchone()[0] if store.has_table(conn, "letture") else 0
        n_sch = conn.execute("SELECT count(*) FROM sintesi_documenti WHERE sintesi IS NOT NULL").fetchone()[0] \
            if store.has_table(conn, "sintesi_documenti") else 0
    finally:
        conn.close()
    name = index.name.split(".")[0]
    py = sys.executable
    mcp_json = json.dumps({"mcpServers": {f"indice-{_slug(name)}": {
        "command": py, "args": ["-m", "indexer.offline", "mcp", str(index)]}}}, indent=2, ensure_ascii=False)
    ai_note = ""
    if n_let:
        ai_note += (f"\nLetture dei rimandi: {n_let} frammenti hanno frasi che rimandano ad altro testo (\"idem c.s.\", "
                    "\"come da offerta\") lette per intero da Claude e verificate sulle fonti; `cerca` le trova per "
                    "significato e le mostra in `letture`, con le fonti. Non sono il testo del documento.\n")
    if n_sch:
        ai_note += (f"\nSchede dei documenti: {n_sch} documenti hanno una scheda (sintesi, parti, importi, scadenze, "
                    "codici, decisioni), scritta da Claude, ogni fatto con la frase e la pagina che lo affermano.\n")
    text = AGENT_GUIDE.format(
        name=name, index=index, root=root, updated=updated, docs=counts.get("documents"),
        chunks=counts.get("chunks"), vectors=f", {counts.get('vectors')} vettori semantici" if vmodel else "",
        vec_note=", e significato con vettori semantici locali" if vmodel else "", slug=_slug(name), python=py,
        mcp_json=mcp_json, ai_tools=", `scheda_documento`" if n_sch else "", ai_note=ai_note)
    guide = index.with_name(name + ".LEGGIMI-agent.md")
    guide.write_text(text, encoding="utf-8")
    index.with_name(name + ".mcp.json").write_text(mcp_json + "\n", encoding="utf-8")
    return guide


def default_index_path(folder: Path, indices_dir: Path) -> Path:
    """indici/<folder name>.indice.sqlite; if that name already belongs to another folder with the same name,
    a short hash of the full path keeps the two apart."""
    import hashlib

    from . import store

    candidate = indices_dir / f"{folder.name or 'radice'}.indice.sqlite"
    if candidate.exists():
        try:
            conn = store.connect(candidate)
            root = store.get_meta(conn, "root")
            conn.close()
        except Exception:
            root = None
        if root and os.path.normcase(root) != os.path.normcase(str(folder)):
            h = hashlib.sha1(os.path.normcase(str(folder)).encode("utf-8")).hexdigest()[:6]
            candidate = indices_dir / f"{folder.name or 'radice'}-{h}.indice.sqlite"
    return candidate


def _print(obj, as_json: bool) -> None:
    if as_json:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n")
        return
    if "risultati" in obj:
        print(f"Percorso: {obj['rotta']['percorso']} — {obj['rotta']['motivo']}")
        for i, r in enumerate(obj["risultati"], 1):
            print(f"\n{i}. {r['citazione']}  (doc {r['document_id']}, {r['data']}, punteggio {r['punteggio']})")
            print("   " + r["testo"].replace("\n", "\n   "))
        if obj.get("nota"):
            print("\n" + obj["nota"])
        return
    if "documenti" in obj and isinstance(obj["documenti"], dict):
        obj = obj["documenti"]
    if "documenti" in obj or "gruppi" in obj:
        print(f"Totale: {obj['totale']}  (filtri: {obj.get('filtri')})")
        for g in obj.get("gruppi", []):
            print("  " + "  ".join(f"{k}={v}" for k, v in g.items()))
        for d in obj.get("documenti", []):
            print(f"  [{d['document_id']}] {d['data']}  {d['file']}  ({d['tipo']}, {d['pagine'] or '-'} p., {d['stato']})")
        return
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _ai_overrides(args: argparse.Namespace) -> dict:
    out: dict = {}
    if args.rimandi or args.ai:
        out["rimandi"] = True
    if args.sintesi or args.ai:
        out["sintesi"] = True
    if args.via:
        out["resolver_via"] = args.via
    if args.modello:
        out["resolver_model"] = args.modello
    return out


def _print_ai(report: dict) -> None:
    if not report:
        return
    if report.get("saltata"):
        print(f"  fase AI saltata: {report['saltata']}", file=sys.stderr)
        return
    for fase in ("rimandi", "sintesi"):
        r = report.get(fase)
        if not r:
            continue
        if fase == "rimandi":
            riga = f"{r.get('risolti', 0)} documenti letti, {r.get('letture', 0)} letture, {r.get('respinte', 0)} respinte"
        else:
            riga = f"{r.get('scritte', 0)} schede, {r.get('fatti', 0)} fatti verificati, {r.get('respinti', 0)} respinti"
        if r.get("costo_usd"):
            riga += f", {r['costo_usd']} USD"
        if r.get("rimasti"):
            riga += f", {r['rimasti']} da rifare al prossimo giro"
        print(f"  fase AI, {fase}: {riga}", file=sys.stderr)
        if r.get("fermata"):
            print(f"  fase AI fermata: {r['fermata']}", file=sys.stderr)
        for e in (r.get("errori") or [])[:5]:
            print(f"    errore: {e}", file=sys.stderr)


def _arricchisci(args: argparse.Namespace) -> int:
    from . import arricchisci, store
    from .build import BuildStats, counts, fill_vectors

    index = Path(args.indice).resolve()
    if not index.exists():
        print(f"ERRORE: file indice non trovato: {index}", file=sys.stderr)
        return 2
    over = _ai_overrides(args)
    if not (over.get("rimandi") or over.get("sintesi")):
        over |= {"rimandi": True, "sintesi": True}
    s = Settings.from_env(**over)
    set_settings(s)
    conn = store.connect(index, write=True)
    try:
        if args.stima:
            st = arricchisci.stima(conn, s, rimandi=s.rimandi, sintesi_=s.sintesi)
            print(json.dumps(st, ensure_ascii=False, indent=2))
            return 0
        report = arricchisci.esegui(conn, s, rimandi=s.rimandi, sintesi_=s.sintesi,
                                    progress=lambda m: print(m, file=sys.stderr, flush=True))
        stats = BuildStats()
        fill_vectors(conn, s, lambda m: print(m, file=sys.stderr, flush=True), stats)
        store.set_meta(conn, "counts", counts(conn))
    finally:
        store.close_standalone(conn)
    _print_ai(report)
    write_agent_guide(index)
    fermata = report.get("saltata") or any(isinstance(v, dict) and v.get("fermata") for v in report.values())
    return 1 if fermata else 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m indexer.offline", description="Indice offline di una cartella")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("indicizza", help="crea o aggiorna il file indice di una cartella")
    a.add_argument("cartella")
    a.add_argument("--indice", help="file indice (default: <cartella-indici>/<nome cartella>.indice.sqlite)")
    a.add_argument("--cartella-indici", default="indici", help="dove mettere il file indice (default: ./indici)")
    a.add_argument("--sposta", action="store_true", help="la cartella dati e' stata spostata: aggiorna l'indice")
    a.add_argument("--escludi", action="append", default=[], metavar="PERCORSO",
                   help="file o cartella (relativo alla cartella) da non indicizzare; si ripete")
    a.add_argument("--vettori", action="store_true", help="aggiunge i vettori semantici (modello locale ~0.5 GB)")
    a.add_argument("--no-ocr", action="store_true", help="non usare Tesseract anche se installato")
    a.add_argument("--processi", type=int, default=0, help="processi di estrazione (default: CPU - 1)")
    a.add_argument("--contesto", choices=["lean", "full", "none"], help="riga di contesto dei frammenti")

    def ai_args(sp: argparse.ArgumentParser) -> None:
        g = sp.add_argument_group("fase AI (facoltativa: manda il testo dei documenti a Claude)")
        g.add_argument("--rimandi", action="store_true", help="legge per intero le frasi che rimandano ad altro testo")
        g.add_argument("--sintesi", action="store_true", help="scrive la scheda di ogni documento (sintesi e fatti)")
        g.add_argument("--ai", action="store_true", help="tutte e due")
        g.add_argument("--via", choices=["claude_code", "api"],
                       help="claude_code: abbonamento di Claude Code su questo PC (default); api: ANTHROPIC_API_KEY")
        g.add_argument("--modello", help="modello Claude (default: claude-opus-5-5)")

    ai_args(a)
    ar = sub.add_parser("arricchisci", help="fase AI su un file indice esistente (rimandi, sintesi)")
    ar.add_argument("indice")
    ar.add_argument("--stima", action="store_true", help="dice solo quanto lavoro c'è, senza chiamare Claude")
    ai_args(ar)

    for name in ("cerca", "trova", "leggi", "sfoglia", "stato", "mcp"):
        sp = sub.add_parser(name)
        sp.add_argument("indice")
        if name == "cerca":
            sp.add_argument("domanda")
            sp.add_argument("--k", type=int, default=8)
            sp.add_argument("--collezione")
            sp.add_argument("--tipo", action="append")
            sp.add_argument("--da")
            sp.add_argument("--a")
            sp.add_argument("--no-instrada", action="store_true")
        if name == "trova":
            sp.add_argument("--nome")
            sp.add_argument("--collezione")
            sp.add_argument("--percorso")
            sp.add_argument("--tipo", action="append")
            sp.add_argument("--ext")
            sp.add_argument("--da")
            sp.add_argument("--a")
            sp.add_argument("--raggruppa")
            sp.add_argument("--ordina", default="date")
            sp.add_argument("--stato")
            sp.add_argument("--limite", type=int, default=100)
            sp.add_argument("--in-scheda", help="parole che devono stare nella scheda del documento")
        if name == "leggi":
            sp.add_argument("document_id", type=int)
            sp.add_argument("--pagine")
        if name == "sfoglia":
            sp.add_argument("cartella", nargs="?", default="")
        sp.add_argument("--json", action="store_true")

    args = p.parse_args(argv)

    if args.cmd == "indicizza":
        from .build import build

        folder = Path(args.cartella).expanduser().resolve()
        index = (Path(args.indice).resolve() if args.indice
                 else default_index_path(folder, Path(args.cartella_indici).expanduser().resolve()))
        s = Settings.from_env(vectors=True if args.vettori else None, ocr=False if args.no_ocr else None,
                              workers=args.processi or None, context_mode=args.contesto, **_ai_overrides(args))
        set_settings(s)
        print(f"Cartella: {folder}\nIndice:   {index}", file=sys.stderr)
        try:
            stats = build(folder, index, s, move=args.sposta, exclude=args.escludi)
        except (ValueError, NotADirectoryError) as exc:
            print(f"ERRORE: {exc}", file=sys.stderr)
            return 2
        guide = write_agent_guide(index)
        print(f"\nFatto in {stats.seconds} s: {stats.extracted} letti, {stats.duplicates} copie, {stats.catalog} solo "
              f"catalogo, {stats.empty} senza testo, {stats.errors} errori, {stats.chunks} frammenti nuovi"
              + (f", {stats.vectors} vettori" if s.vectors else "") + ".", file=sys.stderr)
        for w in stats.warnings[:10]:
            print("  avviso: " + w, file=sys.stderr)
        _print_ai(stats.ai)
        print(f"\nFile indice:        {index}\nIstruzioni agent:   {guide}", file=sys.stderr)
        return 0

    if args.cmd == "arricchisci":
        return _arricchisci(args)

    from .search import Index

    if args.cmd == "mcp":
        from .mcp_server import serve

        serve(args.indice)
        return 0

    idx = Index(args.indice)
    if args.cmd == "cerca":
        res = idx.cerca(args.domanda, k=args.k, collection=args.collezione, kinds=args.tipo, date_from=args.da,
                        date_to=args.a, instrada=not args.no_instrada)
    elif args.cmd == "trova":
        res = idx.trova_documenti(name_contains=args.nome, collection=args.collezione, path_contains=args.percorso,
                                  kinds=args.tipo, ext=args.ext, date_from=args.da, date_to=args.a,
                                  group_by=args.raggruppa, sort=args.ordina, limit=args.limite, status=args.stato,
                                  in_scheda=args.in_scheda)
    elif args.cmd == "leggi":
        res = idx.leggi(args.document_id, args.pagine)
    elif args.cmd == "sfoglia":
        res = idx.sfoglia(args.cartella)
    else:
        res = idx.stato()
    _print(res, args.json or args.cmd in ("leggi", "sfoglia", "stato"))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    raise SystemExit(main())
