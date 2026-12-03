"""The offline index: a data folder in, one SQLite file out, and the queries an agent makes against it.

Needs the ``offline`` extra (PyMuPDF, python-docx, openpyxl, snowballstemmer, ...); skipped without it. Runs with
OCR and vectors off, so it needs neither Tesseract nor a model download.
"""

from __future__ import annotations

import io
import os
import sqlite3
import zipfile
from email.message import EmailMessage
from pathlib import Path

import pytest

pytest.importorskip("pymupdf")
pytest.importorskip("docx")
pytest.importorskip("openpyxl")
pytest.importorskip("snowballstemmer")

from indexer.offline import Index
from indexer.offline.build import build
from indexer.offline.chunking import chunk_documento
from indexer.offline.extract import PageText
from indexer.offline.lexis import fts_query, guess_language
from indexer.offline.route import LOOKUP, SEMANTIC, STRUCTURED, decide
from indexer.offline.settings import Settings

SETTINGS = Settings(ocr=False, vectors=False, workers=2)


def _pdf(path: Path, pages: list[str]) -> None:
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11, fontname="helv")
    doc.save(str(path))
    doc.close()


def _corpus(root: Path) -> Path:
    p = root / "G02556 Claudiana" / "05 Verbali"
    p.mkdir(parents=True)
    _pdf(p / "Verbale_2025-03-12.pdf", [
        "VERBALE RIUNIONE DI CANTIERE\nMontaggio scambiatore E-201 completato. Prova di pressione eseguita a "
        "5,25 bar con esito positivo.",
        "Il fornitore Rossi Valvole comunica un ritardo di tre settimane sulle valvole DN200."])
    off = root / "G02556 Claudiana" / "01 Offerte"
    off.mkdir(parents=True)
    (off / "Elenco_prezzi.txt").write_text(
        "ELENCO PREZZI UNITARI\n\n"
        "13.04.04.01.a Tubazione in acciaio zincato DN 50 posata in vista. m 38,50\n"
        "13.04.04.01.b idem c.s. ma DN 65. m 44,20\n"
        "13.04.04.01.c idem c.s. ma DN 80. m 52,10\n", encoding="utf-8")
    import docx

    d = docx.Document()
    d.add_heading("Distinta materiale centrale termica", 1)
    d.add_paragraph("Caldaia a condensazione 450 kW, bruciatore modulante.")
    d.save(str(off / "Distinta.docx"))
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["codice", "descrizione", "quantita", "prezzo"])
    for i in range(30):
        ws.append([f"P-{100 + i}", f"Pompa circolatore modello {i}", i + 1, 100 + i])
    wb.save(str(off / "Ordini.xlsx"))

    mail = root / "G02556 Claudiana" / "10 Corrispondenza"
    mail.mkdir(parents=True)
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = "rossi@example.com", "ufficio@example.com", "Ritardo consegna valvole"
    m["Date"] = "Mon, 24 Feb 2025 10:15:00 +0100"
    m.set_content("Buongiorno,\nla consegna delle valvole slitta al 05/04/2025.\n\n"
                  "Il giorno 20/02/2025 Mario ha scritto:\n> quando arrivano le valvole?\n")
    m.add_attachment(b"Conferma ordine ORD-2025-031: 4 valvole DN200 PN16.", maintype="text", subtype="plain",
                     filename="conferma_ordine.txt")
    (mail / "ritardo.eml").write_bytes(bytes(m))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("schede/Reflex.txt", "Vaso di espansione Reflex N 500 litri, pressione massima 6 bar.")
    (root / "G02556 Claudiana" / "schede.zip").write_bytes(buf.getvalue())
    (root / "G02556 Claudiana" / "disegno.dwg").write_bytes(b"\0" * 100)
    (root / "Altro").mkdir()
    (root / "Altro" / "copia_verbale.pdf").write_bytes((p / "Verbale_2025-03-12.pdf").read_bytes())
    (root / "Altro" / "Wärmetauscher.txt").write_text(
        "Auslegung Wärmetauscher E-201. Leistung 250 kW, Auslegungsdruck 3,5 bar, Prüfdruck 5,25 bar. "
        "Die Anlage wird mit dem Wärmetauscher betrieben und ist für den Betrieb im Winter ausgelegt.",
        encoding="utf-8")
    (root / "Altro" / "~$lock.docx").write_bytes(b"x")
    return root


@pytest.fixture()
def indexed(tmp_path: Path) -> tuple[Path, Path]:
    root = _corpus(tmp_path / "dati")
    index = tmp_path / "out" / "dati.indice.sqlite"
    build(root, index, SETTINGS, progress=lambda _m: None)
    return root, index


def _status(index: Path) -> dict[str, str]:
    conn = sqlite3.connect(index)
    try:
        return {r[0]: r[1] for r in conn.execute("SELECT rel_path, status FROM documents")}
    finally:
        conn.close()


class TestBuild:
    def test_one_self_contained_file(self, indexed: tuple[Path, Path]) -> None:
        _root, index = indexed
        assert index.exists()
        assert not Path(str(index) + "-wal").exists(), "the WAL must be folded back: one file, copyable as is"

    def test_every_file_gets_the_right_status(self, indexed: tuple[Path, Path]) -> None:
        st = _status(indexed[1])
        # identical content is read once: one of the two copies is the original, the other points to it
        assert sorted([st["G02556 Claudiana/05 Verbali/Verbale_2025-03-12.pdf"], st["Altro/copia_verbale.pdf"]])             == ["duplicate", "extracted"]
        assert st["G02556 Claudiana/disegno.dwg"] == "catalog"
        assert st["G02556 Claudiana/10 Corrispondenza/ritardo.eml!/conferma_ordine.txt"] == "extracted"
        assert st["G02556 Claudiana/schede.zip!/schede/Reflex.txt"] == "extracted"
        assert not any("~$" in k for k in st), "Office lock files are never indexed"

    def test_attachments_with_the_same_name_are_all_indexed(self, tmp_path: Path) -> None:
        # a forwarded thread carries the inline images of every message: several 'image001.txt' in one mail
        root = tmp_path / "dati"
        root.mkdir()
        m = EmailMessage()
        m["From"], m["To"], m["Subject"] = "a@example.com", "b@example.com", "Inoltro"
        m.set_content("Vedi sotto.")
        for body in (b"Primo allegato: valvola DN50.", b"Secondo allegato: pompa P-101.",
                     b"Terzo allegato: vaso Reflex."):
            m.add_attachment(body, maintype="text", subtype="plain", filename="image001.txt")
        (root / "inoltro.eml").write_bytes(bytes(m))
        index = tmp_path / "out" / "dati.indice.sqlite"
        build(root, index, SETTINGS, progress=lambda _m: None)
        st = _status(index)
        assert {k: v for k, v in st.items() if "!/" in k} == {
            "inoltro.eml!/image001.txt": "extracted",
            "inoltro.eml!/image001 (2).txt": "extracted",
            "inoltro.eml!/image001 (3).txt": "extracted",
        }

    def test_document_dates_come_from_name_and_mail(self, indexed: tuple[Path, Path]) -> None:
        idx = Index(indexed[1])
        docs = {d["file"]: d for d in idx.trova_documenti(limit=50)["documenti"]}
        assert docs["G02556 Claudiana/05 Verbali/Verbale_2025-03-12.pdf"]["data"] == "2025-03-12"
        assert docs["G02556 Claudiana/10 Corrispondenza/ritardo.eml"]["data"] == "2025-02-24"
        att = docs["G02556 Claudiana/10 Corrispondenza/ritardo.eml!/conferma_ordine.txt"]
        assert att["data"] == "2025-02-24" and att["fonte_data"] == "parent"

    def test_rerun_reads_nothing(self, indexed: tuple[Path, Path]) -> None:
        root, index = indexed
        stats = build(root, index, SETTINGS, progress=lambda _m: None)
        assert stats.unchanged == stats.files_seen and stats.extracted == 0 and stats.chunks == 0

    def test_incremental_change_remove_and_orphaned_copy(self, indexed: tuple[Path, Path]) -> None:
        root, index = indexed
        (root / "G02556 Claudiana" / "01 Offerte" / "Elenco_prezzi.txt").write_text(
            "13.09.01 Valvola di bilanciamento DN 32. cad 95,00", encoding="utf-8")
        os.remove(root / "G02556 Claudiana" / "05 Verbali" / "Verbale_2025-03-12.pdf")
        stats = build(root, index, SETTINGS, progress=lambda _m: None)
        assert stats.changed == 1 and stats.removed == 1
        st = _status(index)
        assert "G02556 Claudiana/05 Verbali/Verbale_2025-03-12.pdf" not in st
        assert st["Altro/copia_verbale.pdf"] == "extracted", "the copy takes the place of the removed original"
        idx = Index(index)
        assert idx.cerca("valvola di bilanciamento")["risultati"]
        assert idx.cerca("prova di pressione scambiatore")["risultati"][0]["file"] == "Altro/copia_verbale.pdf"

    def test_excluded_files_and_folders_are_left_out(self, tmp_path: Path) -> None:
        """A tool that keeps its own files next to the documents (instructions, outputs) excludes them."""
        root = tmp_path / "progetto"
        (root / "lavoro").mkdir(parents=True)
        (root / "Offerte").mkdir()
        (root / "Offerte" / "offerta.txt").write_text("Offerta pompa P200: 8.400 euro.", encoding="utf-8")
        (root / "lavoro" / "bozza.md").write_text("Bozza scritta dall'agente sulla pompa.", encoding="utf-8")
        (root / "NUCLEO.md").write_text("Istruzioni dell'agente.", encoding="utf-8")
        index = root / "indice" / "indice.sqlite"
        build(root, index, SETTINGS, progress=lambda _m: None, exclude=["lavoro", "nucleo.md", "indice"])
        assert set(_status(index)) == {"Offerte/offerta.txt"}
        build(root, index, SETTINGS, progress=lambda _m: None)  # without the exclusion they come in
        assert {"lavoro/bozza.md", "NUCLEO.md"} <= set(_status(index))

    def test_a_removed_copy_leaves_the_original_alone(self, indexed: tuple[Path, Path]) -> None:
        root, index = indexed
        os.remove(root / "Altro" / "copia_verbale.pdf")
        build(root, index, SETTINGS, progress=lambda _m: None)
        assert _status(index)["G02556 Claudiana/05 Verbali/Verbale_2025-03-12.pdf"] == "extracted"

    def test_chunking_change_rechunks_without_rereading(self, indexed: tuple[Path, Path]) -> None:
        root, index = indexed
        from dataclasses import replace

        stats = build(root, index, replace(SETTINGS, context_mode="full"), progress=lambda _m: None)
        assert stats.rechunked > 0 and stats.extracted == 0

    def test_an_index_belongs_to_one_folder(self, indexed: tuple[Path, Path], tmp_path: Path) -> None:
        other = tmp_path / "altra"
        other.mkdir()
        with pytest.raises(ValueError, match="appartiene"):
            build(other, indexed[1], SETTINGS, progress=lambda _m: None)


class TestSearch:
    def test_hybrid_finds_content_and_cites_the_page(self, indexed: tuple[Path, Path]) -> None:
        res = Index(indexed[1]).cerca("ritardo valvole DN200")
        top = [r for r in res["risultati"] if r["file"].endswith(".pdf")]
        # two short pages travel in one chunk: the citation names both
        assert top and top[0]["pagine"] == "1-2" and top[0]["citazione"].endswith(", p. 1-2]")
        assert len(top[0]["copie_identiche"]) == 1, "the agent is told where the other copy lives"

    def test_stems_match_inflected_forms(self, indexed: tuple[Path, Path]) -> None:
        # "pompe" (plural) must find "Pompa"; "Wärmetauschers" must find "Wärmetauscher"
        idx = Index(indexed[1])
        assert any("Ordini.xlsx" in r["file"] for r in idx.cerca("pompe circolatori")["risultati"])
        assert any("Wärmetauscher" in r["file"] for r in idx.cerca("Leistung des Wärmetauschers")["risultati"])

    def test_numbered_items_are_one_chunk_each(self, indexed: tuple[Path, Path]) -> None:
        res = Index(indexed[1]).cerca("13.04.04.01.b")
        assert res["rotta"]["percorso"] == LOOKUP
        assert res["risultati"][0]["testo"].splitlines()[-1].startswith("13.04.04.01.b")

    def test_table_chunks_repeat_the_column_header(self, indexed: tuple[Path, Path]) -> None:
        idx = Index(indexed[1])
        hits = idx.cerca("P-129", k=1)["risultati"]
        assert hits and "codice | descrizione | quantita | prezzo" in hits[0]["testo"]

    def test_mail_quoted_history_is_not_searchable(self, indexed: tuple[Path, Path]) -> None:
        res = Index(indexed[1]).cerca("quando arrivano", instrada=False)
        assert not any(r["file"].endswith("ritardo.eml") for r in res["risultati"])

    def test_structured_question_answers_from_metadata(self, indexed: tuple[Path, Path]) -> None:
        res = Index(indexed[1]).cerca("quanti pdf ci sono del 2025?")
        assert res["rotta"]["percorso"] == STRUCTURED and "documenti" in res
        # the minutes are dated 2025 by their name; the copy's name carries no date, so its file time dates it
        assert res["documenti"]["totale"] == 1

    def test_find_documents_groups_and_names(self, indexed: tuple[Path, Path]) -> None:
        idx = Index(indexed[1])
        groups = {g["kind"]: g["documenti"] for g in idx.trova_documenti(group_by="kind")["gruppi"]}
        assert groups["pdf"] == 2   # two files, one content: both are files in the folder
        assert idx.trova_documenti(name_contains="elenco prezzi")["totale"] == 1

    def test_read_pages_and_attachments(self, indexed: tuple[Path, Path]) -> None:
        idx = Index(indexed[1])
        mail = idx.trova_documenti(name_contains="ritardo.eml")["documenti"][0]
        res = idx.leggi(mail["document_id"])
        assert "05/04/2025" in res["pagine"][0]["testo"]
        assert res["allegati"][0]["nome"] == "conferma_ordine.txt"
        verbale = idx.trova_documenti(name_contains="Verbale_2025")["documenti"][0]
        assert [p["pagina"] for p in idx.leggi(verbale["document_id"], "2")["pagine"]] == [2]   # copy or not

    def test_browse(self, indexed: tuple[Path, Path]) -> None:
        res = Index(indexed[1]).sfoglia("")
        assert {f["nome"] for f in res["sottocartelle"]} == {"G02556 Claudiana", "Altro"}


class TestRoute:
    @pytest.mark.parametrize(("q", "path"), [
        ("quanti pdf ci sono del 2025?", STRUCTURED),
        ("elenca le mail di marzo 2025", STRUCTURED),
        ("E-201", LOOKUP),
        ("qual è la pressione di prova dello scambiatore?", SEMANTIC),
        ("quali sono le condizioni di pagamento del contratto", SEMANTIC),
    ])
    def test_paths(self, q: str, path: str) -> None:
        assert decide(q).path == path

    def test_period_operators(self) -> None:
        r = decide("documenti dopo il 2024-06-30")
        assert r.filters["date_from"].isoformat() == "2024-07-01"


class TestText:
    def test_language_guess(self) -> None:
        assert guess_language("Il fornitore ha comunicato che la consegna delle valvole è in ritardo di tre "
                              "settimane per il cantiere") == "italian"
        assert guess_language("Die Anlage wird mit dem Wärmetauscher betrieben und ist für den Winter ausgelegt "
                              "und das ist gut") == "german"

    def test_codes_become_phrases(self) -> None:
        assert 'testo : "e 201"' in fts_query("E-201")

    def test_chunker_is_the_archivio_one(self) -> None:
        pages = [PageText(1, "\n".join(f"0{i}.01.001 Voce numero {i} del capitolato." for i in range(1, 6)))]
        assert len(chunk_documento(pages, 800, 120)) == 5
