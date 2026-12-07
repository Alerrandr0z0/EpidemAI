"""Testes de regressão para as correções da auditoria em src/epidemai/rag."""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import epidemai.rag.deepsearch as ds
from epidemai.rag.deepsearch import (
    PaginaWeb,
    _termos_da_pergunta,
    autoridade,
    empacotar,
)
from epidemai.rag.recuperacao.lexical import BM25Lexical
from epidemai.rag.recuperacao.openvino_embedder import OpenVinoEmbedder
from epidemai.rag.recuperacao.openvino_reranker import OpenVinoReranker


def test_retriever_zero_torch_nao_importa_torch_no_init(tmp_path: Path) -> None:
    db_path = tmp_path / "idx.db"
    db = sqlite3.connect(db_path)
    db.execute(
        "CREATE TABLE chunks (id INTEGER PRIMARY KEY, guide TEXT, capitulo TEXT, "
        "secao TEXT, titulo TEXT, contexto TEXT, corpo TEXT, janela INTEGER, "
        "n_palavras INTEGER, texto TEXT, pagina INTEGER)"
    )
    from epidemai.rag.contrato_indice import (
        IndexIdentity,
        calcular_corpus_hash,
        gravar_identidade,
        montar_contexto,
    )

    ctx = montar_contexto("guia-teste", ["Dengue", "DIAGNÓSTICO"], {})
    texto = ctx + "\n\nDengue é uma arbovirose."
    db.execute(
        "INSERT INTO chunks VALUES (1,?,?,?,?,?,?,?,?,?,?)",
        ("guia-teste", "Dengue", "1", "DIAGNÓSTICO", ctx, "Dengue é uma arbovirose.", 0, 10, texto, 1),
    )
    gravar_identidade(
        db,
        IndexIdentity(1, 1, "2026-11-02T00:00:00Z", calcular_corpus_hash([(1, texto)]), 1, None, None, None),
    )
    db.commit()
    db.close()

    codigo = f"""
import sys
from pathlib import Path
from epidemai.core.config import Settings
from epidemai.rag.recuperacao.retriever import Retriever

cfg = Settings(index_db=Path({str(db_path)!r}), rerank_engine="openvino")
r = Retriever(cfg, carregar_modelo=False)
r.fechar()
assert "torch" not in sys.modules, "torch foi importado no __init__ do Retriever"
"""
    raiz = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-c", codigo],
        env=dict(os.environ, PYTHONPATH=str(raiz / "src")),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_openvino_embedder_pad_dinamico_e_manifesto_invalida_cache(tmp_path: Path, monkeypatch) -> None:
    xml = tmp_path / "bekko_int8.xml"
    bin_file = tmp_path / "bekko_int8.bin"
    tok_file = tmp_path / "tokenizer.json"
    xml.write_text("<net/>", encoding="utf-8")
    bin_file.write_bytes(b"peso-v1")
    tok_file.write_text('{"v": 1}', encoding="utf-8")

    class _TokFake:
        @classmethod
        def from_file(cls, path: str):
            return cls()

        def enable_truncation(self, max_length: int) -> None:
            pass

        def token_to_id(self, tok: str):
            return 1 if tok == "<pad>" else None

        def enable_padding(self, pad_id: int, pad_token: str) -> None:
            self.pad_id = pad_id
            self.pad_token = pad_token

    class _CoreFake:
        def compile_model(self, path, device, cfg):
            return object()

    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(Core=_CoreFake))
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=_TokFake))

    emb = OpenVinoEmbedder(tmp_path)
    emb._carregar()
    assert emb._tokenizer.pad_id == 1
    assert emb._tokenizer.pad_token == "<pad>"

    m1 = emb.metadados_manifesto()
    assert m1["tokenizer_class"] == "OpenVinoEmbedder"
    assert m1["embedding_revision"] != "unknown"
    assert m1["tokenizer_revision"] != "unknown"

    bin_file.write_bytes(b"peso-v2")
    emb._manifesto_cache = None
    m2 = emb.metadados_manifesto()
    assert m2["embedding_revision"] != m1["embedding_revision"]


def test_openvino_reranker_carregar_thread_safe(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "openvino_model_int8.xml").write_text("<net/>", encoding="utf-8")
    compilacoes = 0

    class _CoreFake:
        def read_model(self, xml_path):
            return object()

        def compile_model(self, model, device, props=None):
            nonlocal compilacoes
            time.sleep(0.05)
            compilacoes += 1
            return SimpleNamespace(inputs=[])

    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(Core=_CoreFake))
    monkeypatch.setattr(
        "epidemai.core.openvino_runtime.obter_core_openvino",
        lambda: _CoreFake(),
    )
    monkeypatch.setattr(
        "epidemai.core.openvino_runtime.liberar_memoria_arena",
        lambda: None,
    )
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *a, **kw: object(),
    )

    reranker = OpenVinoReranker(tmp_path)
    barreira = threading.Barrier(2)

    def _worker():
        barreira.wait()
        reranker.carregar()

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert compilacoes == 1


def test_bm25_buscar_k_nao_positivo_e_corpus_vazio() -> None:
    bm = BM25Lexical()
    bm.indexar([(1, "dengue hemorrágica"), (2, "influenza sazonal")])
    assert bm.buscar("dengue", 0) == []
    assert bm.buscar("dengue", -3) == []

    bm_vazio = BM25Lexical()
    bm_vazio.indexar([])
    assert bm_vazio.buscar("dengue", 5) == []


def test_deepsearch_termos_da_pergunta_varre_todos_os_chunks() -> None:
    p1 = PaginaWeb(url="https://a.gov.br/1", titulo="P1", chunks=["texto inicial sem termo"])
    p2 = PaginaWeb(url="https://b.gov.br/2", titulo="P2", chunks=["outro texto", "vacina dengue"])
    fora, presente = _termos_da_pergunta("vacina dengue", [p1, p2])
    assert fora == []
    assert set(presente) == {"vacina", "dengue"}


def test_deepsearch_autoridade_rejeita_spoof_e_fetch_bloqueia_ssrf(monkeypatch) -> None:
    assert autoridade("https://who.int.attacker.com/x") is False
    assert autoridade("https://fakegov.br/x") is False
    assert autoridade("https://www.who.int/x") is True
    assert autoridade("https://scielo.br/x") is True

    ok, _, motivo = ds.fetch("http://127.0.0.1:8081/v1/models")
    assert not ok
    assert "bloqueado" in motivo

    ok, _, motivo = ds.fetch("file:///etc/passwd")
    assert not ok
    assert "não permitido" in motivo

    class _RespRedirect:
        status_code = 302
        headers = {"location": "http://127.0.0.1:8002/status"}

        def iter_bytes(self, chunk_size=None):
            return iter(())

    @contextmanager
    def _stream(*args, **kwargs):
        yield _RespRedirect()

    monkeypatch.setattr(ds.httpx, "stream", _stream)
    ok, _, motivo = ds.fetch("https://example.org/redir")
    assert not ok
    assert "bloqueado" in motivo


def test_deepsearch_empacotar_contabiliza_separador_e_sanitiza() -> None:
    pags = {
        0: PaginaWeb(url="https://a.com/1", titulo="A", chunks=["xxxx"]),
        1: PaginaWeb(url="https://b.com/2", titulo="B", chunks=["yyyy"]),
    }
    textos = {0: "xxxx", 1: "yyyy"}
    # Cada bloco tem len("[Fonte N] A — a.com\nxxxx") = 24 chars.
    # 24 + 7 (separador) + 24 = 55 > 50 -> apenas 1 bloco deve caber.
    contexto, blocos = empacotar([0, 1], textos, pags, orcamento=50)
    assert len(blocos) == 1
    assert len(contexto) <= 50


def test_indexar_fatiar_preserva_quebras_de_linha_e_nao_cola_palavras() -> None:
    from epidemai.rag.indexacao.indexar import fatiar

    texto = "Primeira linha termina aqui.\nSegunda linha começa aqui.\n| A | B |"
    partes = fatiar(texto)
    assert len(partes) == 1
    assert "aqui.\nSegunda" in partes[0]
    assert "aqui.\n|" in partes[0]


def test_indexar_construir_falho_nao_escreve_ficha_json(tmp_path: Path, monkeypatch) -> None:
    from epidemai.rag.indexacao import indexar

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "Guia teste.pdf").touch()
    md = tmp_path / "guia-teste.md"
    md.write_text("markdown", encoding="utf-8")
    monkeypatch.setattr(indexar, "converter_com_docling", lambda *_: [md])
    monkeypatch.setattr(indexar, "parse_markdown", lambda _: [])
    monkeypatch.setattr(indexar, "paginar", lambda *_: {})

    destino_dir = tmp_path / "out"
    destino_dir.mkdir()
    candidato = destino_dir / "candidato.db"

    try:
        indexar.construir_candidato(docs, candidato)
    except ValueError:
        pass
    assert not (destino_dir / "ficha.json").exists()


def test_paginas_offset_direto_usa_impresso_do_sumario_sem_global() -> None:
    from epidemai.rag.indexacao import paginas

    assert not hasattr(paginas, "_cache_paginas")
    paginas_texto = [
        paginas.norm("Sumário"),
        paginas.norm("Capítulo Dengue Epidemiologia"),
    ]
    # Mesmo com ruído em impressas[2]=2024, o sumário declara página 15 -> offset 13.
    offset = paginas._offset_direto(
        {2: 2024},
        {"Capítulo Dengue Epidemiologia": 15},
        paginas_texto,
    )
    assert offset == 13


def test_rerank_score_propagado_e_limiar_minimo_abstem(tmp_path: Path, monkeypatch) -> None:
    import numpy as np
    from epidemai.core.config import Settings
    from epidemai.rag.contrato_indice import (
        IndexIdentity,
        calcular_corpus_hash,
        gravar_identidade,
        montar_contexto,
    )
    from epidemai.rag.recuperacao.retriever import Retriever

    db_path = tmp_path / "idx.db"
    db = sqlite3.connect(db_path)
    db.execute(
        "CREATE TABLE chunks (id INTEGER PRIMARY KEY, guide TEXT, capitulo TEXT, "
        "secao TEXT, titulo TEXT, contexto TEXT, corpo TEXT, janela INTEGER, "
        "n_palavras INTEGER, texto TEXT, pagina INTEGER)"
    )
    ctx = montar_contexto("guia-teste", ["Dengue", "DIAGNÓSTICO"], {})
    texto = ctx + "\n\nDengue é uma arbovirose."
    db.execute(
        "INSERT INTO chunks VALUES (1,?,?,?,?,?,?,?,?,?,?)",
        ("guia-teste", "Dengue", "1", "DIAGNÓSTICO", ctx, "Dengue é uma arbovirose.", 0, 10, texto, 1),
    )
    gravar_identidade(
        db,
        IndexIdentity(1, 1, "2026-11-02T00:00:00Z", calcular_corpus_hash([(1, texto)]), 1, None, None, None),
    )
    db.commit()
    db.close()

    cfg = Settings(
        index_db=db_path,
        rerank_enabled=True,
        rerank_engine="openvino",
        rerank_limiar_minimo=0.5,
    )
    r = Retriever(cfg, carregar_modelo=False)
    r._V = np.ones((1, 4), dtype=np.float32)
    r._ids = [1]
    monkeypatch.setattr(r, "buscar_denso", lambda p, k: [1])
    monkeypatch.setattr(r, "buscar_bm25", lambda p, k: [1])
    monkeypatch.setattr(r, "_rerank_com_scores", lambda p, c, k: ([1], {1: -2.0}))
    assert r.buscar("pergunta fora de escopo") == []

    monkeypatch.setattr(r, "_rerank_com_scores", lambda p, c, k: ([1], {1: 1.5}))
    hits = r.buscar("dengue")
    assert len(hits) == 1
    assert hits[0].rerank_score == 1.5
    assert hits[0].como_dict()["rerank_score"] == 1.5
    r.fechar()


def test_build_context_max_blocos_limita_blocos_e_pula_residual() -> None:
    from epidemai.rag.geracao.contexto import build_context
    from epidemai.rag.recuperacao.retriever import SearchHit

    hits = [
        SearchHit(chunk_id=i, score=1.0, titulo=f"T{i}", contexto="c", corpo="texto " * 10, guia="G", capitulo="C", secao="S")
        for i in range(1, 5)
    ]
    _, blocos = build_context(hits, limite_caracteres=5000, max_blocos=2)
    assert len(blocos) == 2


def test_recusa_aceita_markdown_e_preambulos_de_modelos_pequenos() -> None:
    from epidemai.rag.geracao.recusa import eh_recusa

    assert eh_recusa("**Não encontrei** essa informação nos trechos.") is True
    assert eh_recusa("Desculpe, não há informações sobre isso.") is True
    assert eh_recusa("Com base no contexto fornecido, não há detalhes suficientes.") is True
    assert eh_recusa("Não há transmissão sustentada entre humanos [Fonte 1].") is False


def test_config_e_pipeline_sub1b_parametrizacao() -> None:
    from epidemai.core.config import Settings
    from epidemai.rag.geracao.contexto import INSTRUCOES_CONCISA
    from epidemai.rag.pipeline import RagPipeline

    cfg = Settings(
        llm_prompt_conciso=True,
        contexto_max_blocos=3,
        llm_temperature=0.0,
        llm_top_k=20,
        llm_top_p=0.85,
        llm_chars_por_token=2.8,
        llm_n_historico=2,
        llm_repeat_penalty=1.0,
        llm_presence_penalty=1.5,
        llm_enable_thinking=False,
    )
    p = RagPipeline.__new__(RagPipeline)
    p.cfg = cfg
    assert p._instrucoes("o que é dengue?") == INSTRUCOES_CONCISA
    assert cfg.llm_repeat_penalty == 1.0
    assert cfg.llm_presence_penalty == 1.5
    assert cfg.llm_enable_thinking is False


