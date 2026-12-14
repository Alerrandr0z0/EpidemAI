"""Testes da promoção do Convexo topk_minmax (alpha=0.65) + coerência sem reranker."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

from epidemai.core.config import Settings
from epidemai.rag.recuperacao.retriever import Retriever


def test_defaults_convexo_topk_sem_reranker():
    cfg = Settings()
    assert cfg.rerank_enabled is False
    assert cfg.fusao_convexa_alpha == 0.65
    assert cfg.coerencia_agravo_penalidade_convexo == 0.25


def test_coerencia_agravo_com_penalidade_override():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE chunks (id INT PRIMARY KEY, capitulo TEXT)")
    db.executemany(
        "INSERT INTO chunks VALUES (?, ?)",
        [(1, "Leptospirose"), (2, "Dengue")],
    )
    ret = Retriever.__new__(Retriever)
    ret.db = db
    ret.cfg = SimpleNamespace(coerencia_agravo_penalidade=3.5)
    ordem, scores = ret._aplicar_coerencia_agravo(
        "Quais os sinais de alarme da dengue?",
        [1, 2],
        {1: 0.90, 2: 0.80},
        penalidade_override=0.25,
    )
    assert ordem == [2, 1]
    assert round(scores[1], 4) == 0.65
    assert round(scores[2], 4) == 0.80
