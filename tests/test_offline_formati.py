"""Every file has text, or says why not: the readers of drawings, models, signed files, archives, mailboxes, unknown
extensions, and the build that reads a file again when what it waited for arrives.

Needs the ``offline`` extra (with ezdxf and asn1crypto); skipped without it. OCR, vectors and audio off.
"""

from __future__ import annotations

import io
import json
import mailbox
import sqlite3
import sys
import tarfile
import zipfile
from email.message import EmailMessage
from pathlib import Path

import pytest

pytest.importorskip("pymupdf")
pytest.importorskip("ezdxf")
pytest.importorskip("asn1crypto")

from indexer.offline.build import _read_again, build
from indexer.offline.catalog import classify, no_text_reason
from indexer.offline.extract import READER_VERSION, extract_file
from indexer.offline.extract.generic import sniff_kind
from indexer.offline.extract.legacy import rtf_to_text
from indexer.offline.extract.model import decode_step
from indexer.offline.settings import Settings, set_settings

SETTINGS = Settings(ocr=False, vectors=False, workers=1, audio=False)


@pytest.fixture(autouse=True)
def _settings():
    set_settings(SETTINGS)
    yield


def _text(res) -> str:
    return "\n".join(p.text for p in res.pages)


def _pdf_bytes(text: str) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11, fontname="helv")
    out = doc.tobytes()
    doc.close()
    return out


def _dxf(path: Path) -> None:
    import ezdxf

    doc = ezdxf.new("R2018", setup=True)
    msp = doc.modelspace()
    doc.layers.add("M-CANALI")
    msp.add_text("PIANTA PIANO TERRA", dxfattribs={"layer": "M-CANALI"})
    msp.add_mtext("Locale tecnico UTA\\Pquota +3,50 m")
    for i in range(5):
        msp.add_text("P01").set_placement((i * 10, 5))
    blk = doc.blocks.new("CARTIGLIO")
    blk.add_attdef("TITOLO", (0, 0))
    blk.add_attdef("NUMERO", (0, 5))
    blk.add_text("Studio Tecnico Prova").set_placement((0, 10))
    sheet = doc.layouts.new("Tavola 01")
    ins = sheet.add_blockref("CARTIGLIO", (0, 0))
    ins.add_auto_attribs({"TITOLO": "Impianto meccanico - pianta", "NUMERO": "M-101"})
    doc.saveas(path)


IFC = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');
FILE_NAME('Ospedale.ifc','2025-03-12T10:00:00',('Ing. Rossi'),('Studio Prova'),'','Revit','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCPROJECT('0YvctVUKr0kugbFTf53O9L',$,'Ospedale Claudiana',$,$,$,$,$,$);
#2=IFCBUILDINGSTOREY('1YvctVUKr0kugbFTf53O9L',$,'Piano terra',$,$,$,$,$,.ELEMENT.,0.);
#3=IFCWALL('2YvctVUKr0kugbFTf53O9L',$,'Muro perimetrale 30 cm',$,'Basic Wall',$,$,$,$);
#4=IFCWALL('3YvctVUKr0kugbFTf53O9L',$,'Muro perimetrale 30 cm',$,'Basic Wall',$,$,$,$);
#5=IFCDOOR('4YvctVUKr0kugbFTf53O9L',$,'Porta REI 60 sala macchine',$,$,$,$,$,$,$,$,$,$);
#6=IFCPROPERTYSINGLEVALUE('FireRating',$,IFCLABEL('REI 120'),$);
#7=IFCPROPERTYSINGLEVALUE('IsExternal',$,IFCBOOLEAN(.T.),$);
#8=IFCPROPERTYSET('5YvctVUKr0kugbFTf53O9L',$,'Pset_WallCommon',$,(#6,#7));
#9=IFCSPACE('6YvctVUKr0kugbFTf53O9L',$,'Locale UTA',$,$,$,$,'Centrale \\X2\\00E8\\X0\\ tecnica',.ELEMENT.,.INTERNAL.,$);
ENDSEC;
END-ISO-10303-21;
"""


class TestCatalog:
    def test_every_extension_is_read_or_has_a_reason(self) -> None:
        for name in ("a.dwg", "a.dxf", "a.ifc", "a.p7m", "a.mp4", "a.7z", "a.vsdx", "a.heic", "a.sconosciuto", "a"):
            assert classify(name).read_content, name
        assert classify("a.dwg").kind == "cad" and classify("a.mp3").kind == "media"
        assert classify("setup.exe").read_content is False
        assert "programma" in (no_text_reason(".exe") or "")
        assert "3D" in (no_text_reason(".skp") or "")

    def test_content_sniffing(self) -> None:
        assert sniff_kind(b"%PDF-1.7\n") == "pdf"
        assert sniff_kind(b"SQLite format 3\x00") == "sqlite"
        assert sniff_kind(b"PK\x03\x04") == "zip"
        assert sniff_kind(b"Relazione tecnica, quota 3,50 m") == "text"
        assert sniff_kind(b"\x00\x01\x02\x03binary") is None
        assert sniff_kind(b"\x00\x00\x00\x18ftypheic") == "image"


class TestDrawings:
    def test_dxf_text_attributes_layouts_and_layers(self, tmp_path: Path) -> None:
        p = tmp_path / "pianta.dxf"
        _dxf(p)
        res = extract_file(p, "cad")
        text = _text(res)
        assert "PIANTA PIANO TERRA" in text and "Locale tecnico UTA" in text and "quota +3,50 m" in text
        assert "P01 (x5)" in text, "a repeated tag is written once with its count"
        assert "TITOLO: Impianto meccanico - pianta" in text and "NUMERO: M-101" in text
        assert "Studio Tecnico Prova" in text, "text drawn inside a block (title block) is read"
        assert any(pg.text.startswith("## Layout: Tavola 01") for pg in res.pages)
        assert "M-CANALI" in text

    def test_dwg_without_converter_says_what_is_missing(self, tmp_path: Path, monkeypatch) -> None:
        from indexer.offline.extract import tools

        for f in ("oda", "dwg2dxf", "accoreconsole"):
            monkeypatch.setattr(tools, f, lambda: None)
        p = tmp_path / "pianta.dwg"
        p.write_bytes(b"AC1032" + b"\x00" * 200)
        res = extract_file(p, "cad")
        assert res.needs == "dwg" and not res.pages and res.meta["dwg_version"] == "2018"

    @pytest.mark.skipif(sys.platform != "win32", reason="the stand-in converter is a .cmd")
    def test_dwg_goes_through_the_converter(self, tmp_path: Path, monkeypatch) -> None:
        """A stand-in for dwg2dxf (it copies a ready DXF): the plumbing from DWG to text, without a real converter."""
        from indexer.offline.extract import tools

        ready = tmp_path / "pronto.dxf"
        _dxf(ready)
        fake = tmp_path / "dwg2dxf.cmd"
        fake.write_text(f'@echo off\r\ncopy /y "{ready}" "%3" >nul\r\n', encoding="ascii")
        monkeypatch.setattr(tools, "oda", lambda: None)
        monkeypatch.setattr(tools, "accoreconsole", lambda: None)
        monkeypatch.setattr(tools, "dwg2dxf", lambda: str(fake))
        p = tmp_path / "Tavola M-101 è.dwg"
        p.write_bytes(b"AC1032" + b"\x00" * 200)
        res = extract_file(p, "cad")
        assert "libredwg" in res.method and "NUMERO: M-101" in _text(res)


class TestModels:
    def test_ifc_project_elements_and_properties(self, tmp_path: Path) -> None:
        p = tmp_path / "ospedale.ifc"
        p.write_text(IFC, encoding="utf-8")
        res = extract_file(p, "cad")
        text = _text(res)
        assert "IFCPROJECT: Ospedale Claudiana" in text and "Piano terra" in text
        assert "Muro perimetrale 30 cm | Basic Wall (x2)" in text
        assert "Pset_WallCommon: FireRating = REI 120; IsExternal = .T." in text
        assert "Centrale è tecnica" in text, "\\X2\\ escapes are decoded"
        assert "Ing. Rossi" in text and res.meta["schema"] == "IFC4"
        assert "0YvctVUKr0kugbFTf53O9L" not in text, "GlobalIds are not text"

    def test_step_escapes(self) -> None:
        assert decode_step("l''acqua \\X2\\00E000E8\\X0\\") == "l'acqua àè"
        assert decode_step("\\S\\h") == "è"


class TestSigned:
    def _p7m(self, content: bytes) -> bytes:
        from asn1crypto import cms

        sd = cms.SignedData({"version": "v1", "digest_algorithms": [],
                             "encap_content_info": {"content_type": "data", "content": content},
                             "signer_infos": []})
        return cms.ContentInfo({"content_type": "signed_data", "content": sd}).dump()

    def test_signed_pdf_is_read_as_a_pdf(self, tmp_path: Path) -> None:
        p = tmp_path / "contratto.pdf.p7m"
        p.write_bytes(self._p7m(_pdf_bytes("Contratto di appalto lavori impianto")))
        res = extract_file(p, "signed")
        assert res.kind == "pdf" and "Contratto di appalto" in _text(res) and res.method.startswith("p7m->")

    def test_doubly_signed_xml_invoice(self, tmp_path: Path) -> None:
        xml = (b"<?xml version='1.0'?><FatturaElettronica><CedentePrestatore><Denominazione>Rossi Valvole srl"
               b"</Denominazione></CedentePrestatore><ImportoTotaleDocumento>1250.00</ImportoTotaleDocumento>"
               b"</FatturaElettronica>")
        p = tmp_path / "IT01234567890_00001.xml.p7m"
        p.write_bytes(self._p7m(self._p7m(xml)))
        text = _text(extract_file(p, "signed"))
        assert "Denominazione: Rossi Valvole srl" in text and "ImportoTotaleDocumento: 1250.00" in text


class TestOther:
    def test_rtf_without_libreoffice(self) -> None:
        raw = rb"{\rtf1\ansi\ansicpg1252{\fonttbl{\f0 Arial;}}\f0 Verbale\par prova \'e8 ok " + bytes([92]) + rb"u8364?\par}"
        assert rtf_to_text(raw) == "Verbale\nprova è ok €"

    def test_sqlite_database(self, tmp_path: Path) -> None:
        p = tmp_path / "commesse.db"
        with sqlite3.connect(p) as c:
            c.execute("CREATE TABLE commesse (codice TEXT, cliente TEXT)")
            c.execute("INSERT INTO commesse VALUES ('G02556', 'Ospedale Claudiana')")
        text = _text(extract_file(p, classify("commesse.db").kind))
        assert "## Tabella: commesse" in text and "G02556 | Ospedale Claudiana" in text

    def test_unknown_extension_holding_a_pdf_and_one_holding_text(self, tmp_path: Path) -> None:
        a = tmp_path / "relazione.xyz"
        a.write_bytes(_pdf_bytes("Relazione di calcolo strutturale"))
        res = extract_file(a, "other")
        assert res.kind == "pdf" and "Relazione di calcolo" in _text(res)
        b = tmp_path / "LEGGIMI"
        b.write_text("Istruzioni di montaggio della pompa P200", encoding="utf-8")
        assert "pompa P200" in _text(extract_file(b, "other"))
        c = tmp_path / "dati.qqq"
        c.write_bytes(bytes(range(256)) * 10)
        assert extract_file(c, "other").no_text

    def test_visio_package(self, tmp_path: Path) -> None:
        p = tmp_path / "schema.vsdx"
        with zipfile.ZipFile(p, "w") as z:
            z.writestr("[Content_Types].xml", "<Types/>")
            z.writestr("visio/pages/page1.xml", "<PageContents><Shapes><Shape><Text>Quadro elettrico QE3 "
                                                "alimentazione UTA</Text></Shape></Shapes></PageContents>")
        assert "Quadro elettrico QE3" in _text(extract_file(p, "office"))

    def test_mbox_becomes_one_mail_per_message(self, tmp_path: Path) -> None:
        p = tmp_path / "posta.mbox"
        box = mailbox.mbox(str(p))
        for subj in ("Ritardo valvole", "Conferma ordine"):
            m = EmailMessage()
            m["From"], m["Subject"] = "a@b.it", subj
            m.set_content(f"Testo: {subj}")
            box.add(m)
        box.flush()
        box.close()
        res = extract_file(p, "mail")
        assert [c.ext for c in res.children] == [".eml", ".eml"] and "Ritardo valvole" in _text(res)

    def test_media_without_whisper_waits_for_it(self, tmp_path: Path) -> None:
        p = tmp_path / "riunione.mp3"
        p.write_bytes(b"ID3" + b"\x00" * 100)
        res = extract_file(p, "media")
        assert res.needs == "audio" and not res.pages


def _corpus(root: Path) -> None:
    d = root / "Commessa"
    d.mkdir(parents=True)
    _dxf(d / "pianta.dxf")
    (d / "modello.ifc").write_text(IFC, encoding="utf-8")
    (d / "setup.exe").write_bytes(b"MZ" + b"\x00" * 100)
    (d / "riunione.mp3").write_bytes(b"ID3" + b"\x00" * 100)
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("scheda.txt", "Scheda tecnica del vaso di espansione Reflex")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        data = inner.getvalue()
        info = tarfile.TarInfo("interno.zip")
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))
    (d / "consegna.tar.gz").write_bytes(buf.getvalue())


class TestBuild:
    def _status(self, index: Path) -> dict[str, tuple[str, str, str | None, dict]]:
        with sqlite3.connect(index) as c:
            return {r[0]: (r[1], r[2], r[3], json.loads(r[4] or "{}")) for r in c.execute(
                "SELECT rel_path, status, kind, warning, meta_json FROM documents")}

    def test_formats_in_one_build(self, tmp_path: Path) -> None:
        root = tmp_path / "dati"
        _corpus(root)
        index = tmp_path / "indice.sqlite"
        stats = build(root, index, SETTINGS, progress=lambda _m: None)
        st = self._status(index)
        assert st["Commessa/pianta.dxf"][:2] == ("extracted", "cad")
        assert st["Commessa/modello.ifc"][:2] == ("extracted", "cad")
        assert st["Commessa/setup.exe"][0] == "catalog" and "programma" in st["Commessa/setup.exe"][2]
        assert st["Commessa/riunione.mp3"][0] == "empty" and st["Commessa/riunione.mp3"][3]["_manca"] == "audio"
        nested = "Commessa/consegna.tar.gz!/interno.zip!/scheda.txt"
        assert st[nested][0] == "extracted", "an archive inside an archive is read"
        assert stats.waiting == {"audio": 1}
        again = build(root, index, SETTINGS, progress=lambda _m: None)
        assert again.unchanged == again.files_seen and again.retried == 0

    def test_old_catalogued_files_are_read_again_once(self, tmp_path: Path) -> None:
        root = tmp_path / "dati"
        _corpus(root)
        index = tmp_path / "indice.sqlite"
        build(root, index, SETTINGS, progress=lambda _m: None)
        with sqlite3.connect(index) as c:  # as an index of the version that only catalogued drawings left it
            c.execute("UPDATE documents SET status = 'catalog', meta_json = '{}' WHERE rel_path = 'Commessa/pianta.dxf'")
        stats = build(root, index, SETTINGS, progress=lambda _m: None)
        assert stats.retried == 1 and self._status(index)["Commessa/pianta.dxf"][0] == "extracted"

    def test_read_again_when_the_tool_arrives(self) -> None:
        row = {"status": "empty", "meta_json": json.dumps({"_manca": "tesseract", "_lettore": READER_VERSION})}
        assert _read_again(row, {"tesseract": True}) and not _read_again(row, {"tesseract": False})
        partial = {"status": "extracted", "meta_json": json.dumps({"_manca": "tesseract", "_lettore": READER_VERSION})}
        assert _read_again(partial, {"tesseract": True}), "a PDF with some scanned pages is completed"
        done = {"status": "catalog", "meta_json": json.dumps({"_lettore": READER_VERSION})}
        assert not _read_again(done, {"tesseract": True})
