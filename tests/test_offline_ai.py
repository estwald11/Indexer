"""The AI phase of the offline index (indexer.offline.arricchisci): the resolver's readings and the document cards,
with a fake model in the shape of the Anthropic SDK. No network, no `claude`."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("snowballstemmer")

from indexer.offline import arricchisci, risolutore, store
from indexer.offline.build import build
from indexer.offline.search import Index
from indexer.offline.settings import Settings

CAPITOLATO = """03 APPARECCHI SANITARI
Premessa: gli apparecchi sono in porcellana vetrificata bianca.
03.02.001 Telaio per lavabo in acciaio zincato, altezza regolabile, completo di staffe e raccordi.
03.02.002 Idem c.s., ma per vuotatoi.
03.02.003 Idem, diametro 26x3 mm
04 TUBAZIONI
04.01.001 Tubo multistrato PE-Xb/Al/PE-Xb in rotoli
"""

VERBALE = """VERBALE DI CANTIERE N. 7
Cantiere Scuola Bolzano, riunione del 12 marzo 2025.
Presenti: Mario Rossi (direttore lavori), Impianti Alto Adige Srl (appaltatore).
Si approva l'offerta n. 2025/118 della ditta Termotecnica Srl per un importo di euro 48.500,00 per la fornitura
delle pompe di circolazione della centrale termica.
La consegna delle pompe deve avvenire entro il 30 aprile 2025, con il collaudo nella settimana successiva.
Il direttore lavori chiede gli schemi aggiornati della centrale prima della consegna.
"""


class LimitError(Exception):
    status_code = 429


class FakeClaude:
    """Answers the resolver and the summaries as a model would, plus one invented reading and one invented amount
    that the verification must reject."""

    def __init__(self, limit_first: int = 0) -> None:
        self.calls: list[str] = []
        self.limit_first = limit_first
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **params):
        if self.limit_first:
            self.limit_first -= 1
            raise LimitError("rate limited")
        system = params["system"][0]["text"]
        blocks = params["messages"][0]["content"]
        doc = next(b["text"] for b in blocks if b["text"].startswith("<document"))
        if system.startswith("You write the record card"):
            self.calls.append("sintesi")
            data = self._card(doc)
        else:
            self.calls.append("rimandi")
            data = self._readings(blocks[-1]["text"])
        return SimpleNamespace(stop_reason="end_turn", model=params["model"],
                               content=[SimpleNamespace(type="text", text=json.dumps(data, ensure_ascii=False))],
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=100))

    @staticmethod
    def _readings(listed: str) -> dict:
        out = {}
        for pid, text in re.findall(r'<passage id="(p\d+)">\n(.*?)\n</passage>', listed, re.S):
            items = []
            if "Idem c.s., ma per vuotatoi" in text:
                items.append({"quote": "Idem c.s., ma per vuotatoi", "refers_to": ["03.02.001 Telaio per lavabo"],
                              "standalone": "Telaio per vuotatoi in acciaio zincato, altezza regolabile, completo "
                                            "di staffe e raccordi."})
            if "Idem, diametro 26x3 mm" in text:
                # DN 110 is nowhere in the sources: a plausible detail the model added, to be rejected
                items.append({"quote": "Idem, diametro 26x3 mm", "refers_to": ["03.02.001"],
                              "standalone": "Telaio per lavabo DN 110 in acciaio zincato, diametro 26x3 mm."})
            out[pid] = items
        return out

    @staticmethod
    def _card(doc: str) -> dict:
        empty = {"value": "", "quote": ""}
        if "VERBALE" not in doc:
            return {"summary": "", "doc_type": "capitolato", "date": empty, "parties": [], "amounts": [],
                    "deadlines": [], "codes": [], "decisions": []}
        return {
            "summary": "Verbale della riunione di cantiere del 12 marzo 2025 alla Scuola Bolzano: si approva "
                       "l'offerta 2025/118 di Termotecnica Srl per euro 48.500,00 e la consegna delle pompe entro "
                       "il 30 aprile 2025.",
            "doc_type": "verbale",
            "date": {"value": "2025-03-12", "quote": "riunione del 12 marzo 2025"},
            "parties": [{"value": "Mario Rossi", "what": "direttore lavori",
                         "quote": "Mario Rossi (direttore lavori)"}],
            "amounts": [{"value": "euro 48.500,00", "what": "offerta Termotecnica",
                         "quote": "per un importo di euro 48.500,00"},
                        {"value": "euro 99.000,00", "what": "variante", "quote": "per un importo di euro 48.500,00"}],
            "deadlines": [{"value": "30 aprile 2025", "what": "consegna delle pompe",
                           "quote": "La consegna delle pompe deve avvenire entro il 30 aprile 2025"}],
            "codes": [{"value": "2025/118", "what": "offerta", "quote": "offerta n. 2025/118"}],
            "decisions": [],
        }


def _settings(**kw) -> Settings:
    base = {"ocr": False, "workers": 1, "rimandi": True, "sintesi": True, "resolver_concorrenza": 1,
            "resolver_via": "api"}
    return Settings(**(base | kw))


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    data = tmp_path / "dati"
    (data / "Capitolati").mkdir(parents=True)
    (data / "Verbali").mkdir()
    (data / "Capitolati" / "capitolato.txt").write_text(CAPITOLATO, encoding="utf-8")
    (data / "Verbali" / "verbale-cantiere.txt").write_text(VERBALE, encoding="utf-8")
    return data


@pytest.fixture()
def built(corpus: Path, tmp_path: Path):
    fake = FakeClaude()
    index = tmp_path / "dati.indice.sqlite"
    stats = build(corpus, index, _settings(), progress=lambda m: None, ai_client=fake)
    return corpus, index, fake, stats


# --- the resolver ---------------------------------------------------------------------------------------------------

def test_a_reading_makes_the_passage_findable_by_what_it_means(built):
    _corpus, index, _fake, stats = built
    assert stats.ai["rimandi"]["letture"] == 1 and stats.ai["rimandi"]["respinte"] == 1
    idx = Index(index)
    res = idx.cerca("telaio vuotatoi acciaio zincato", instrada=False)
    top = res["risultati"][0]
    assert top["testo"].endswith("03.02.002 Idem c.s., ma per vuotatoi.")
    assert "letto come" not in top["testo"]                 # the document's text, never the model's
    (lettura,) = top["letture"]
    assert lettura["frase"] == "Idem c.s., ma per vuotatoi"
    assert lettura["si_legge"].startswith("Telaio per vuotatoi")
    assert lettura["fonti"][0]["file"] == "Capitolati/capitolato.txt"
    assert lettura["fonti"][0]["inizia_con"].startswith("03.02.001 Telaio per lavabo")
    assert "nota_letture" in res


def test_an_invented_detail_is_rejected_and_never_searchable(built):
    _corpus, index, _fake, _stats = built
    conn = store.connect(index)
    (rej,) = risolutore.respinte(conn)
    assert "110" in rej["reason"]
    surfaces = " ".join(r[0] for r in conn.execute("SELECT testo FROM chunks_fts"))
    assert "DN 110" not in surfaces
    conn.close()


def test_a_second_run_asks_nothing_and_a_changed_file_only_itself(built, tmp_path):
    corpus, index, _fake, _stats = built
    again = FakeClaude()
    build(corpus, index, _settings(), progress=lambda m: None, ai_client=again)
    assert again.calls == []
    (corpus / "Verbali" / "verbale-cantiere.txt").write_text(VERBALE + "Prossima riunione da fissare.\n",
                                                             encoding="utf-8")
    changed = FakeClaude()
    build(corpus, index, _settings(), progress=lambda m: None, ai_client=changed)
    assert sorted(changed.calls) == ["rimandi", "sintesi"]


def test_answers_are_cached_in_the_index_file(built):
    corpus, index, _fake, _stats = built
    conn = sqlite3.connect(index)
    conn.execute("DELETE FROM ai_stato")
    conn.execute("DELETE FROM sintesi_documenti")
    conn.commit()
    conn.close()
    again = FakeClaude()
    build(corpus, index, _settings(), progress=lambda m: None, ai_client=again)
    assert again.calls == []                              # every answer came from ai_cache
    assert Index(index).cerca("telaio vuotatoi acciaio zincato", instrada=False)["risultati"][0]["letture"]


def test_rechunking_rewrites_the_readings_from_the_cache(built):
    corpus, index, _fake, _stats = built
    conn = store.connect(index)
    before = {r[0] for r in conn.execute("SELECT chunk_id FROM letture")}
    conn.close()
    again = FakeClaude()
    stats = build(corpus, index, _settings(context_mode="full"), progress=lambda m: None, ai_client=again)
    assert stats.rechunked == 2
    assert again.calls == []        # same passages, same document: the same requests, answered by ai_cache
    conn = store.connect(index)
    after = {r[0] for r in conn.execute("SELECT chunk_id FROM letture")}
    assert after and not (after & before)                   # on the new chunks, none left on the old ones
    assert risolutore.conta(conn)["letture"] == 1
    conn.close()
    top = Index(index).cerca("telaio vuotatoi acciaio zincato", instrada=False)["risultati"][0]
    assert top["letture"] and top["testo"].startswith("[")  # context line in full mode, still no reading in text


# --- the cards ------------------------------------------------------------------------------------------------------

def test_the_card_keeps_only_verified_facts(built):
    _corpus, index, _fake, stats = built
    assert stats.ai["sintesi"]["respinti"] >= 1
    idx = Index(index)
    doc = idx.trova_documenti(name_contains="verbale")["documenti"][0]
    sc = idx.scheda(doc["document_id"])
    assert sc["tipo"] == "verbale" and sc["data"] == "2025-03-12"
    importi = [f["valore"] for f in sc["fatti"]["importi"]]
    assert importi == ["euro 48.500,00"]                     # the invented 99.000 is not there
    assert sc["fatti"]["importi"][0]["pagina"] == 1
    assert sc["fatti"]["codici"][0]["frase"] == "offerta n. 2025/118"


def test_a_verified_date_replaces_the_file_date(built):
    _corpus, index, _fake, _stats = built
    idx = Index(index)
    (doc,) = idx.trova_documenti(date_from="2025-03-01", date_to="2025-03-31")["documenti"]
    assert doc["file"].endswith("verbale-cantiere.txt") and doc["fonte_data"] == "sintesi"


def test_cards_show_in_lists_filter_them_and_come_with_the_pages(built):
    _corpus, index, _fake, _stats = built
    idx = Index(index)
    found = idx.trova_documenti(in_scheda="Termotecnica 2025/118")
    assert found["totale"] == 1 and "sintesi" in found["documenti"][0]
    assert idx.trova_documenti(in_scheda="Grundfos")["totale"] == 0
    page = idx.leggi(found["documenti"][0]["document_id"])
    assert page["scheda"]["fatti"]["parti"][0]["valore"] == "Mario Rossi"
    st = idx.stato()
    assert st["ai"]["schede_dei_documenti"]["con_sintesi"] == 1
    assert st["ai"]["letture_dei_rimandi"]["letture"] == 1


def test_the_mcp_server_offers_the_card_tool(built):
    pytest.importorskip("mcp")
    from indexer.offline.mcp_server import build_server

    _corpus, index, _fake, _stats = built
    server = build_server(index)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert "scheda_documento" in names
    assert "Letture dei rimandi" in server.instructions and "Schede dei documenti" in server.instructions


# --- running it: availability, limits, the command ------------------------------------------------------------------

def test_without_claude_the_index_is_built_and_says_why(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr("indexer.offline.claude_cli.find_claude_cli", lambda: None)
    index = tmp_path / "x.indice.sqlite"
    stats = build(corpus, index, _settings(resolver_via="claude_code"), progress=lambda m: None)
    assert "non trovato" in stats.ai["saltata"]
    assert Index(index).cerca("telaio lavabo", instrada=False)["risultati"]


def test_a_usage_limit_waits_and_resumes(corpus, tmp_path):
    index = tmp_path / "y.indice.sqlite"
    build(corpus, index, _settings(rimandi=False, sintesi=False), progress=lambda m: None)
    fake = FakeClaude(limit_first=1)
    slept: list[float] = []
    conn = store.connect(index, write=True)
    try:
        report = arricchisci.esegui(conn, _settings(), rimandi=True, sintesi_=False, progress=lambda m: None,
                                    client=fake, sleep=slept.append)
    finally:
        store.close_standalone(conn)
    assert len(slept) == 1 and slept[0] >= 60
    assert report["rimandi"]["letture"] == 1 and "fermata" not in report["rimandi"]


def test_a_limit_beyond_the_wait_stops_and_the_next_run_resumes(corpus, tmp_path):
    index = tmp_path / "z.indice.sqlite"
    build(corpus, index, _settings(rimandi=False, sintesi=False), progress=lambda m: None)
    conn = store.connect(index, write=True)
    try:
        report = arricchisci.esegui(conn, _settings(resolver_attesa_max_h=0), rimandi=True, sintesi_=False,
                                    progress=lambda m: None, client=FakeClaude(limit_first=99), sleep=lambda s: None)
        assert "fermata" in report["rimandi"]
        report = arricchisci.esegui(conn, _settings(), rimandi=True, sintesi_=False, progress=lambda m: None,
                                    client=FakeClaude())
        assert report["rimandi"]["letture"] == 1
    finally:
        store.close_standalone(conn)


def test_claude_code_gets_the_same_request_on_stdin_and_the_schema_as_an_argument(tmp_path):
    seen = {}

    def run(cmd, **kw):
        seen["cmd"], seen["input"] = cmd, kw["input"]
        out = {"type": "result", "subtype": "success", "is_error": False, "result": "",
               "structured_output": {"p1": []}}
        return SimpleNamespace(stdout=json.dumps(out), stderr="", returncode=0)

    s = _settings(resolver_via="claude_code")
    doc = risolutore.documento_da_pagine(1, "a.txt", "a.txt", "text", [(1, CAPITOLATO)])
    p = risolutore.Passaggio(1, 0, "03.02.002 Idem c.s., ma per vuotatoi.", None, (1, 1))
    params = risolutore.richiesta(doc, [p], [], 1, s)
    r = risolutore.ClaudeCode(s, cli="claude.exe", run=run).chiama(params)
    assert r.dati == {"p1": []}
    cmd = seen["cmd"]
    assert cmd[:2] == ["claude.exe", "-p"] and "--json-schema" in cmd and cmd[cmd.index("--tools") + 1] == ""
    assert "Idem c.s., ma per vuotatoi" in seen["input"] and "<document" in seen["input"]


def test_a_session_limit_from_claude_code_carries_its_reset_time():
    def run(cmd, **kw):
        out = {"type": "result", "subtype": "success", "is_error": True,
               "result": "You've hit your session limit · resets 3:20pm (Europe/Rome)"}
        return SimpleNamespace(stdout=json.dumps(out), stderr="", returncode=1)

    s = _settings(resolver_via="claude_code")
    doc = risolutore.documento_da_pagine(1, "a.txt", "a.txt", "text", [(1, CAPITOLATO)])
    p = risolutore.Passaggio(1, 0, "x", None, (1, 1))
    with pytest.raises(risolutore.ErroreModello) as e:
        risolutore.ClaudeCode(s, cli="claude.exe", run=run).chiama(risolutore.richiesta(doc, [p], [], 1, s))
    assert e.value.limite and e.value.riprende is not None and e.value.riprende.hour == 15


@pytest.mark.skipif(os.name != "nt", reason="npm shims are a Windows matter")
def test_an_npm_shim_is_resolved_to_the_real_executable(tmp_path):
    from indexer.offline.claude_cli import _real_exe

    shim = tmp_path / "claude.cmd"
    shim.write_text("@echo off\n", encoding="utf-8")
    exe = tmp_path / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    assert _real_exe(str(shim)) == str(exe)
    assert _real_exe(str(exe)) == str(exe)
