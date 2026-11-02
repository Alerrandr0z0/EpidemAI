"""Reranker ColBERT (Fase 2): MaxSim puro e defaults de flag.

A suíte NÃO carrega fastembed/ONNX (sem modelo, índice ou LLM no CI):
o modelo real só é exercitado no benchmark `make avaliar`.
"""
import numpy as np
import pytest
import sqlite3
from dataclasses import replace
from types import SimpleNamespace

from epidemai.colbert import pontuar_maxsim
from epidemai.retrieval import Retriever


def test_maxsim_soma_maximos_por_token_da_query():
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    d = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert pontuar_maxsim(q, d) == 2.0


def test_maxsim_deterministico_em_dim_96():
    rng = np.random.default_rng(7)
    a, b = rng.normal(size=(5, 96)).astype("float32"), rng.normal(size=(30, 96)).astype("float32")
    assert pontuar_maxsim(a, b) == pontuar_maxsim(a, b)


def test_flag_default_e_cross_encoder():
    from epidemai.config import Settings
    assert Settings().rerank_engine == "cross-encoder"


def test_retriever_despacha_para_colbert_e_preserva_ids(monkeypatch):
    class FalsoColbert:
        def pontuar(self, pergunta, documentos):
            assert pergunta == "tratamento de SRAG"
            assert documentos == ["doc dez", "doc vinte"]
            return np.array([0.1, 0.9])

    r = Retriever.__new__(Retriever)
    r.cfg = SimpleNamespace(
        rerank_enabled=True, rerank_engine="colbert",
        rerank_2_model="", rerank_2_k=0,
    )
    r.db = sqlite3.connect(":memory:")
    r.db.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, texto TEXT)")
    r.db.executemany("INSERT INTO chunks VALUES (?, ?)",
                     [(10, "doc dez"), (20, "doc vinte")])
    monkeypatch.setattr(r, "_colbert", lambda: FalsoColbert())

    assert r.rerank("tratamento de SRAG", [10, 20], 2) == [20, 10]


def test_engine_desconhecido_e_erro_de_configuracao():
    from epidemai.config import Settings

    with pytest.raises(ValueError, match="rerank_engine"):
        Settings(rerank_engine="desconhecido")


def test_status_nao_carrega_modelos(retriever, monkeypatch):
    monkeypatch.setattr(retriever, "_ce", lambda *a: pytest.fail("não deve carregar CE"))
    monkeypatch.setattr(retriever, "_colbert", lambda: pytest.fail("não deve carregar ColBERT"))
    status = retriever.reranker_status()
    assert status["loaded"] is False
    assert status["engine"] == "cross-encoder"


def test_status_colbert_e_honesto_antes_do_carregamento():
    from epidemai.colbert import ColBertReranker

    status = ColBertReranker("modelo-teste").status()
    assert status["experimental"] is True
    assert status["model"] == "modelo-teste"
    assert status["backend"] == "CPUExecutionProvider"
    assert status["precision"] == "unknown"
    assert status["loaded"] is False


def test_colbert_repassa_batch_ao_fastembed():
    from epidemai.colbert import ColBertReranker

    class Engine:
        def query_embed(self, pergunta):
            return iter([np.ones((1, 2))])

        def passage_embed(self, textos, batch_size):
            assert batch_size == 3
            return iter([np.ones((1, 2)) for _ in textos])

    motor = ColBertReranker(batch_size=3)
    motor._engine = Engine()
    assert motor.pontuar("q", ["texto"]).shape == (1,)


def test_colbert_registra_tempos_e_quantidade_de_vetores_por_passagem():
    from epidemai.colbert import ColBertReranker

    class Engine:
        def query_embed(self, pergunta):
            return iter([np.ones((1, 2))])

        def passage_embed(self, textos, batch_size):
            return iter([np.ones((2, 2)), np.ones((3, 2))])

    motor = ColBertReranker(batch_size=2)
    motor._engine = Engine()
    motor.pontuar("q", ["a", "b"])
    assert motor.diagnostico["passage_tokens"] == [2, 3]
    assert motor.diagnostico["passage_embed_ms"] >= 0
    assert motor.diagnostico["maxsim_ms"] >= 0
    assert motor.diagnostico["truncamento"] == "unknown"


@pytest.mark.parametrize("engine,segundo,esperados", [
    ("cross-encoder", "", ["ce"]),
    ("colbert", "", ["colbert"]),
    ("colbert", "segundo", ["colbert", "segundo"]),
])
def test_warmup_usa_apenas_engines_configurados(retriever, monkeypatch, engine, segundo, esperados):
    retriever.cfg = replace(retriever.cfg, rerank_enabled=True, rerank_engine=engine,
                            cross_encoder_model="ce", rerank_2_model=segundo)
    carregados = []

    class CE:
        def predict(self, pares, **kwargs):
            assert len(pares) == 1
            return np.array([1.0])

    class Colbert:
        def pontuar(self, pergunta, documentos):
            assert len(documentos) == 1
            return np.array([1.0])

    def ce(nome, *args):
        if nome not in retriever._ce_models:
            carregados.append(nome)
            retriever._ce_models[nome] = CE()
        return retriever._ce_models[nome]

    def colbert():
        if not hasattr(retriever, "_colbert_model"):
            carregados.append("colbert")
            retriever._colbert_model = Colbert()
        return retriever._colbert_model

    monkeypatch.setattr(retriever, "_ce", ce)
    monkeypatch.setattr(retriever, "_colbert", colbert)
    retriever.warmup_reranker()
    retriever.warmup_reranker()
    assert carregados == esperados
