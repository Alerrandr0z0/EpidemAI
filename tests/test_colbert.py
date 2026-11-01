"""Reranker ColBERT (Fase 2): MaxSim puro e defaults de flag.

A suíte NÃO carrega fastembed/ONNX (sem modelo, índice ou LLM no CI):
o modelo real só é exercitado no benchmark `make avaliar`.
"""
import numpy as np
import sqlite3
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
