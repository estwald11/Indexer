"""The sources view of the offline index: the cited page, with the passage highlighted, for every kind of document --
PDF boxes, Word/Excel/mail blocks, attachments and archive members taken out again, signed files unwrapped, the index
text for the rest -- and the MCP tools and view resource that carry it to the host.

Needs the ``offline`` extra
skipped without it. OCR and vectors off.
"""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import zipfile
from email.message import EmailMessage
from pathlib import Path

import pytest

pytest.importorskip("pymupdf")
pytest.importorskip("docx")
pytest.importorskip("openpyxl")
pytest.importorskip("ezdxf")
pytest.importorskip("asn1crypto")

from indexer.offline import fonti as F
from indexer.offline.build import build
from indexer.offline.locate import locate
from indexer.offline.settings import Settings, set_settings

SETTINGS = Settings(ocr=False, vectors=False, workers=1, audio=False)


@pytest.fixture(autouse=True)
def _settings():
    set_settings(SETTINGS)
    F._bytes_cache.clear()
    F._words_cache.clear()
    F._preview_cache.clear()
    yield


def _pdf_bytes(pages: list[str]) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11, fontname="helv")
    out = doc.tobytes()
    doc.close()
    return out


def _docx_bytes() -> bytes:
    import docx

    d = docx.Document()
    d.add_heading("Relazione tecnica", 1)
    d.add_paragraph("Premessa generale sul cantiere e sulle lavorazioni previste.")
    d.add_paragraph("La pompa di calore P-200 ha una potenza nominale di 45 kW e alimenta il circuito radiante.")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text = "Codice"
    t.rows[0].cells[1].text = "VLV-778"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _xlsx(path: Path) -> None:
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Riepilogo"
    ws.append(["Voce", "Importo"])
    ws.append(["Totale lavori", 1000])
    ws2 = wb.create_sheet("Computo")
    ws2.append(["Codice", "Descrizione", "Importo"])
    ws2.append(["A.01", "Scavo di sbancamento", 12500])
    ws2.append(["B.07", "Calcestruzzo armato fondazioni C25/30", 340723.8])
    wb.save(path)


def _p7m(content: bytes) -> bytes:
    from asn1crypto import cms

    sd = cms.SignedData({"version": "v1", "digest_algorithms": [],
                         "encap_content_info": {"content_type": "data", "content": content}, "signer_infos": []})
    return cms.ContentInfo({"content_type": "signed_data", "content": sd}).dump()


VERBALE = ["Verbale di riunione n. 12 del 14 febbraio 2025.\nPresenti: direzione lavori, impresa, committente.",
           "Punto 3. La consegna dei lavori del secondo lotto slitta al 30 giugno 2025 per il ritardo delle forniture "
           "di quadri elettrici.\nPunto 4. La penale giornaliera resta di 250 euro per ogni giorno di ritardo."]


def _corpus(root: Path) -> None:
    (root / "verbali").mkdir(parents=True)
    (root / "verbali" / "verbale_12.pdf").write_bytes(_pdf_bytes(VERBALE))
    (root / "relazione.docx").write_bytes(_docx_bytes())
    _xlsx(root / "computo.xlsx")
    m = EmailMessage()
    m["From"], m["To"], m["Subject"], m["Date"] = "dl@example.com", "impresa@example.com", "Offerta", \
        "Fri, 14 Feb 2025 10:00:00 +0100"
    m.set_content("Buongiorno,\n\nin allegato l'offerta aggiornata.\n\nCordiali saluti")
    m.add_attachment(_pdf_bytes(["Offerta n. 45/2025: fornitura e posa di serramenti in alluminio, importo "
                                 "complessivo 87.400 euro IVA esclusa."]),
                     maintype="application", subtype="pdf", filename="offerta.pdf")
    (root / "offerta.eml").write_bytes(m.as_bytes())
    with zipfile.ZipFile(root / "consegna.zip", "w") as z:
        z.writestr("documenti/relazione2.docx", _docx_bytes())
    (root / "contratto.pdf.p7m").write_bytes(_p7m(_pdf_bytes(["Contratto di appalto: il corrispettivo a corpo "
                                                               "ammonta a 1.250.000 euro oltre IVA."])))
    import ezdxf

    doc = ezdxf.new("R2018")
    msp = doc.modelspace()
    msp.add_text("PIANTA PIANO TERRA")
    msp.add_text("Locale tecnico UTA quota +3,50")
    doc.saveas(root / "pianta.dxf")
    (root / "note.txt").write_text("Prima nota sul sopralluogo.\n\nIl quadro QE-3 va spostato nel locale "
                                   "tecnico entro marzo.\n\nUltima nota.", encoding="utf-8")


@pytest.fixture(scope="module")
def indice(tmp_path_factory) -> Path:
    set_settings(SETTINGS)
    root = tmp_path_factory.mktemp("dati")
    _corpus(root)
    index = root.parent / (root.name + ".sqlite")
    build(root, index, SETTINGS, progress=lambda _m: None)
    return index


def _conn(index: Path):
    conn = sqlite3.connect(index)
    conn.row_factory = sqlite3.Row
    return conn


def _id(conn, rel: str) -> int:
    return conn.execute("SELECT id FROM documents WHERE rel_path = ?", (rel,)).fetchone()[0]


def _root(conn) -> str:
    return json.loads(conn.execute("SELECT value FROM meta WHERE key = 'root'").fetchone()[0])


class TestAnteprima:
    def test_pdf_page_with_the_quote_boxed(self, indice: Path) -> None:
        conn = _conn(indice)
        a = F.anteprima(conn, _root(conn), _id(conn, "verbali/verbale_12.pdf"), 2,
                        "La penale giornaliera resta di 250 euro")
        assert a["tipo"] == "pdf" and a["pagina"] == 2 and a["pagine"] == 2
        assert a["immagine"].startswith("data:image/jpeg;base64,")
        assert a["come"] == "quote" and len(a["riquadri"]) == 1
        x0, y0, x1, y1 = a["riquadri"][0]
        assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
        assert a["file_name"] == "verbale_12.pdf" and a["percorso"] == "verbali/verbale_12.pdf"

    def test_ocr_misreads_still_match_a_copied_quote(self, indice: Path) -> None:
        conn = _conn(indice)
        a = F.anteprima(conn, _root(conn), _id(conn, "verbali/verbale_12.pdf"), 2,
                        "consegna dei lavori del secondo lotto slita al 30 giugno 2025")
        assert a["come"] == "quote" and a["riquadri"]

    def test_a_paraphrase_needs_strong_evidence(self, indice: Path) -> None:
        conn = _conn(indice)
        a = F.anteprima(conn, _root(conn), _id(conn, "verbali/verbale_12.pdf"), 2, "",
                        "La penale per il ritardo è di 250 euro al giorno.")
        assert a["come"] == "context" and a["riquadri"]
        b = F.anteprima(conn, _root(conn), _id(conn, "verbali/verbale_12.pdf"), 2, "", "Il progetto va bene.")
        assert b["come"] == "" and b["riquadri"] == []

    def test_word_block_marked(self, indice: Path) -> None:
        conn = _conn(indice)
        a = F.anteprima(conn, _root(conn), _id(conn, "relazione.docx"), 1,
                        "pompa di calore P-200 ha una potenza nominale di 45 kW")
        assert a["tipo"] == "word" and a["come"] == "quote" and len(a["segnati"]) == 1
        assert f'data-b="{a["segnati"][0]}">La pompa di calore P-200' in a["html"]

    def test_excel_sheet_and_row(self, indice: Path) -> None:
        conn = _conn(indice)
        a = F.anteprima(conn, _root(conn), _id(conn, "computo.xlsx"), 2, "B.07 Calcestruzzo armato fondazioni")
        assert a["tipo"] == "excel" and a["fogli"] == ["Riepilogo", "Computo"] and a["pagina"] == 2
        assert a["segnati"] and "340723.8" in a["html"]

    def test_mail_and_its_attachment(self, indice: Path) -> None:
        conn = _conn(indice)
        m = F.anteprima(conn, _root(conn), _id(conn, "offerta.eml"), 1, "in allegato l'offerta aggiornata")
        assert m["tipo"] == "mail" and m["segnati"] and m["allegati"] == ["offerta.pdf"]
        a = F.anteprima(conn, _root(conn), _id(conn, "offerta.eml!/offerta.pdf"), 1,
                        "importo complessivo 87.400 euro IVA esclusa")
        assert a["tipo"] == "pdf" and a["come"] == "quote" and a["riquadri"]

    def test_archive_member(self, indice: Path) -> None:
        conn = _conn(indice)
        a = F.anteprima(conn, _root(conn), _id(conn, "consegna.zip!/documenti/relazione2.docx"), 1,
                        "potenza nominale di 45 kW")
        assert a["tipo"] == "word" and a["segnati"]

    def test_signed_pdf_is_shown_as_the_pdf_inside(self, indice: Path) -> None:
        conn = _conn(indice)
        a = F.anteprima(conn, _root(conn), _id(conn, "contratto.pdf.p7m"), 1,
                        "il corrispettivo a corpo ammonta a 1.250.000 euro")
        assert a["tipo"] == "pdf" and a["riquadri"]

    def test_other_formats_show_the_index_text(self, indice: Path) -> None:
        conn = _conn(indice)
        a = F.anteprima(conn, _root(conn), _id(conn, "note.txt"), 1, "Il quadro QE-3 va spostato nel locale tecnico")
        assert a["tipo"] == "testo" and a["come"] == "quote"
        assert f'data-b="{a["segnati"][0]}">Il quadro QE-3' in a["html"]
        d = F.anteprima(conn, _root(conn), _id(conn, "pianta.dxf"), 1, "Locale tecnico UTA quota +3,50")
        assert d["tipo"] == "testo" and d["segnati"]

    def test_document_text_is_escaped(self, indice: Path, tmp_path: Path) -> None:
        blocks = F._text_blocks("<script>alert(1)</script>\n\nseconda")
        assert blocks == ["<script>alert(1)</script>", "seconda"]
        assert F._text_blocks("## Spazio modello\nPIANTA\nUTA\n## Layout Tavola 01\nM-101") == [
            "## Spazio modello", "PIANTA\nUTA", "## Layout Tavola 01", "M-101"]
        conn = _conn(indice)
        a = F.anteprima(conn, None, _id(conn, "note.txt"), 1)   # no root: the index text all the same
        assert a["tipo"] == "testo" and "<script" not in a["html"]

    def test_missing_document(self, indice: Path) -> None:
        conn = _conn(indice)
        assert F.anteprima(conn, _root(conn), 999999, 1) is None


class TestVista:
    def test_citations_grouped_by_document(self, indice: Path) -> None:
        conn = _conn(indice)
        v, r = _id(conn, "verbali/verbale_12.pdf"), _id(conn, "relazione.docx")
        d = F.dati_vista(conn, [{"document_id": v, "pagina": 2, "frase": "penale giornaliera"},
                                {"document_id": r, "pagina": 1, "frase": "pompa di calore"},
                                {"document_id": v, "pagina": 1, "frase": "Verbale di riunione"},
                                {"document_id": v, "pagina": 2, "frase": "penale giornaliera"},
                                {"document_id": 999999, "pagina": 1},
                                {"document_id": _id(conn, "offerta.eml!/offerta.pdf"), "pagina": 1}])
        assert [f["n"] for f in d["fonti"]] == [1, 2, 3, 4]
        assert d["fonti"][3]["cartella"] == "in offerta.eml"
        assert [p["pagina"] for p in d["fonti"][0]["passaggi"]] == [2, 1]
        assert d["fonti"][0]["cartella"] == "verbali" and d["fonti"][2]["accessibile"] is False
        assert "verbali/verbale_12.pdf (p. 2, p. 1)" in F.riepilogo(d)

    def test_locate_without_words(self) -> None:
        assert locate([], "qualcosa", "") == ([], "")


class TestServer:
    def test_tools_view_and_resource(self, indice: Path) -> None:
        pytest.importorskip("mcp")
        from indexer.offline.mcp_server import MIME_APP, VISTA_FONTI, build_server

        server = build_server(indice)

        async def run():
            tools = {t.name: t for t in await server.list_tools()}
            res = await server.read_resource(VISTA_FONTI)
            listed = await server.list_resources()
            conn = _conn(indice)
            did = _id(conn, "verbali/verbale_12.pdf")
            shown = await server.call_tool("mostra_fonti", {"fonti": [{"document_id": did, "pagina": 2,
                                                                         "frase": "penale giornaliera resta"}]})
            page = await server.call_tool("anteprima_fonte", {"document_id": did, "pagina": 2,
                                                              "frase": "penale giornaliera resta di 250 euro"})
            return tools, list(res), listed, shown, page

        tools, res, listed, shown, page = asyncio.run(run())
        assert tools["mostra_fonti"].meta["ui"]["resourceUri"] == VISTA_FONTI
        assert tools["anteprima_fonte"].meta["ui"]["visibility"] == ["app"]
        assert any(str(r.uri) == VISTA_FONTI and r.mimeType == MIME_APP for r in listed)
        assert res[0].mime_type == MIME_APP and "ui/notifications/tool-result" in res[0].content
        assert shown.structuredContent["fonti"][0]["file_name"] == "verbale_12.pdf"
        assert "verbali/verbale_12.pdf (p. 2)" in shown.content[0].text
        assert page.structuredContent["riquadri"] and page.structuredContent["come"] == "quote"
