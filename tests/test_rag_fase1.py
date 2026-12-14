"""Testes unitários para as melhorias da Fase 1 da pipeline RAG."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from epidemai.core.config import Settings
from epidemai.rag.pipeline import RagPipeline
from epidemai.rag.recuperacao.retriever import RetrievalTrace, SearchHit


def test_settings_fase1_defaults_e_desligamento(monkeypatch) -> None:
    s = Settings()
    assert s.rerank_batch == 20
    assert s.openvino_rerank_batch == 1
    assert s.pool_dedup_jaccard == 0.50
    assert s.denso_limiar_minimo == 0.46
    assert s.rerank_limiar_minimo == -0.5

    monkeypatch.setenv("EPIDEMAI_DENSO_LIMIAR", "off")
    monkeypatch.setenv("EPIDEMAI_RERANK_LIMIAR", "none")
    s_off = Settings()
    assert s_off.denso_limiar_minimo is None
    assert s_off.rerank_limiar_minimo is None


def test_sem_duplicatas_remove_near_duplicate_jaccard_e_preserva_distintos(retriever, monkeypatch) -> None:
    textos = {
        1: "Indivíduo que resida em área onde se registrem casos de dengue com febre alta cefaleia mialgia intensa prostração e exantema.",
        2: "Indivíduo que resida em área onde se registrem casos de dengue com febre alta cefaleia mialgia intensa prostração e exantema maculopapular.",
        3: "Indivíduo que resida em área onde se registrem casos de leptospirose com exposição a água contaminada por urina de roedores e icterícia.",
    }
    monkeypatch.setattr(
        retriever,
        "db",
        type("MockDB", (), {"execute": lambda _self, _sql, params: type("Cur", (), {"fetchone": lambda _s: (textos[params[0]],)})()})(),
    )
    retriever.cfg = replace(retriever.cfg, pool_dedup_jaccard=0.50)

    res = retriever._sem_duplicatas([1, 2, 3])
    assert res == [1, 3]


def test_pre_gate_denso_aborta_ood_sem_chamar_bm25_ou_rerank(retriever, monkeypatch) -> None:
    retriever._emb_model = object()
    retriever.cfg = replace(retriever.cfg, denso_limiar_minimo=0.46, rerank_enabled=True)
    monkeypatch.setattr(retriever, "_scores_brutos", lambda _q: np.array([0.21, 0.35, 0.41], dtype=np.float32))

    chamou = {"bm25": False, "rerank": False}
    monkeypatch.setattr(retriever, "buscar_bm25", lambda *_a, **_kw: chamou.__setitem__("bm25", True) or [])
    monkeypatch.setattr(retriever, "_rerank_com_scores", lambda *_a, **_kw: chamou.__setitem__("rerank", True) or ([], {}))

    tr = RetrievalTrace()
    hits = retriever.buscar("Qual a receita de bolo de cenoura?", trace=tr)

    assert hits == []
    assert chamou["bm25"] is False
    assert chamou["rerank"] is False
    assert tr.rerank == []


def test_empacotar_preserva_rank_1_grande_mesmo_com_gatilho_ancora() -> None:
    pipe = RagPipeline(cfg=Settings(), retriever=object())
    grande_rank1 = SearchHit(
        chunk_id=494,
        score=0.015,
        rerank_score=7.5,
        titulo="INDICAÇÃO",
        contexto="Influenza",
        corpo="Crianças na faixa etária de 6 meses a menores de 6 anos, gestantes, puérperas, idosos. " * 25,
        guia="GVS",
        capitulo="Influenza",
        secao="1",
    )
    pequeno_rank2 = SearchHit(
        chunk_id=449,
        score=0.032,
        rerank_score=4.0,
        titulo="OUTRO",
        contexto="Influenza",
        corpo="Texto curto secundário.",
        guia="GVS",
        capitulo="Influenza",
        secao="2",
    )
    _, blocos = pipe._empacotar("Quem tem direito à vacina contra influenza?", [grande_rank1, pequeno_rank2])
    assert [b.chunk_id for b in blocos] == [494, 449]


def test_warmup_aciona_embeddings_lexical_e_reranker() -> None:
    chamadas: list[str] = []

    class DummyRetriever:
        embeddings_carregados = True

        def warmup_embeddings(self) -> None:
            chamadas.append("emb")

        def warmup_lexical(self) -> None:
            chamadas.append("bm25")

        def warmup_reranker(self) -> None:
            chamadas.append("rerank")

    class DummyLLM:
        def chat(self, *_a, **_kw) -> str:
            chamadas.append("llm")
            return "ok"

    pipe = RagPipeline(cfg=Settings(rerank_enabled=True), llm=DummyLLM(), retriever=DummyRetriever())
    marcas = pipe.warmup()

    assert chamadas == ["emb", "bm25", "rerank", "llm"]
    assert "bm25_s" in marcas
