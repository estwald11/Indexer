"""Command line of the offline index: ``python -m indexer.offline <command> ...``.

    indicizza CARTELLA [--indice FILE] [--vettori] [--no-ocr]   build or update the index file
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
`stato_indice`.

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
    finally:
        conn.close()
    name = index.name.split(".")[0]
    py = sys.executable
    mcp_json = json.dumps({"mcpServers": {f"indice-{_slug(name)}": {
        "command": py, "args": ["-m", "indexer.offline", "mcp", str(index)]}}}, indent=2, ensure_ascii=False)
    text = AGENT_GUIDE.format(
        name=name, index=index, root=root, updated=updated, docs=counts.get("documents"),
        chunks=counts.get("chunks"), vectors=f", {counts.get('vectors')} vettori semantici" if vmodel else "",
        vec_note=", e significato con vettori semantici locali" if vmodel else "", slug=_slug(name), python=py,
        mcp_json=mcp_json)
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
    a.add_argument("--vettori", action="store_true", help="aggiunge i vettori semantici (modello locale ~0.5 GB)")
    a.add_argument("--no-ocr", action="store_true", help="non usare Tesseract anche se installato")
    a.add_argument("--processi", type=int, default=0, help="processi di estrazione (default: CPU - 1)")
    a.add_argument("--contesto", choices=["lean", "full", "none"], help="riga di contesto dei frammenti")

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
                              workers=args.processi or None, context_mode=args.contesto)
        set_settings(s)
        print(f"Cartella: {folder}\nIndice:   {index}", file=sys.stderr)
        try:
            stats = build(folder, index, s, move=args.sposta)
        except (ValueError, NotADirectoryError) as exc:
            print(f"ERRORE: {exc}", file=sys.stderr)
            return 2
        guide = write_agent_guide(index)
        print(f"\nFatto in {stats.seconds} s: {stats.extracted} letti, {stats.duplicates} copie, {stats.catalog} solo "
              f"catalogo, {stats.empty} senza testo, {stats.errors} errori, {stats.chunks} frammenti nuovi"
              + (f", {stats.vectors} vettori" if s.vectors else "") + ".", file=sys.stderr)
        for w in stats.warnings[:10]:
            print("  avviso: " + w, file=sys.stderr)
        print(f"\nFile indice:        {index}\nIstruzioni agent:   {guide}", file=sys.stderr)
        return 0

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
                                  group_by=args.raggruppa, sort=args.ordina, limit=args.limite, status=args.stato)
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
