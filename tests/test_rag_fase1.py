"""Testes unitários para as melhorias da Fase 1 da pipeline RAG."""
from __future__ import annotations

from dataclasses import replace

from epidemai.core.config import Settings
from epidemai.rag.pipeline import RagPipeline
from epidemai.rag.recuperacao.retriever import SearchHit


def test_settings_fase1_defaults() -> None:
    s = Settings()
    assert s.pool_dedup_jaccard == 0.65
    assert s.denso_limiar_minimo == 0.46


def test_settings_denso_limiar_desliga_por_env(monkeypatch) -> None:
    monkeypatch.setenv("EPIDEMAI_DENSO_LIMIAR", "off")
    assert Settings().denso_limiar_minimo is None


def test_pre_gate_denso_aborta_ood_sem_chamar_bm25(retriever, monkeypatch) -> None:
    import numpy as np
    from epidemai.rag.recuperacao.retriever import RetrievalTrace

    retriever.cfg = replace(retriever.cfg, denso_limiar_minimo=0.46)
    retriever._emb_model = object()
    monkeypatch.setattr(retriever, "_scores_brutos", lambda _q: np.array([0.21, 0.35], dtype=np.float32))
    monkeypatch.setattr(retriever, "buscar_denso", lambda _q, _k: [4, 5])
    chamou_bm25 = False

    def _bm25_proibido(*_a, **_kw):
        nonlocal chamou_bm25
        chamou_bm25 = True
        return np.zeros(len(retriever._ids), dtype=np.float32)

    monkeypatch.setattr(retriever._lexical(), "buscar_scores", _bm25_proibido)
    trace = RetrievalTrace()
    assert retriever.buscar("receita de bolo de cenoura", trace=trace) == []
    assert not chamou_bm25
    assert trace.pool == []
    assert trace.selecionados == []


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


def test_empacotar_preserva_rank_1_grande_mesmo_com_gatilho_ancora() -> None:
    pipe = RagPipeline(cfg=Settings(), retriever=object())
    grande_rank1 = SearchHit(
        chunk_id=494,
        score=0.95,
        titulo="INDICAÇÃO",
        contexto="Influenza",
        corpo="Crianças na faixa etária de 6 meses a menores de 6 anos, gestantes, puérperas, idosos. " * 25,
        guia="GVS",
        capitulo="Influenza",
        secao="1",
    )
    pequeno_rank2 = SearchHit(
        chunk_id=449,
        score=0.72,
        titulo="OUTRO",
        contexto="Influenza",
        corpo="Texto curto secundário.",
        guia="GVS",
        capitulo="Influenza",
        secao="2",
    )
    _, blocos = pipe._empacotar("Quem tem direito à vacina contra influenza?", [grande_rank1, pequeno_rank2])
    assert [b.chunk_id for b in blocos] == [494, 449]


def test_warmup_aciona_embeddings_e_lexical() -> None:
    chamadas: list[str] = []

    class DummyRetriever:
        embeddings_carregados = True

        def warmup_embeddings(self) -> None:
            chamadas.append("emb")

        def warmup_lexical(self) -> None:
            chamadas.append("bm25")

    class DummyLLM:
        def chat(self, *_a, **_kw) -> str:
            chamadas.append("llm")
            return "ok"

    pipe = RagPipeline(cfg=Settings(), llm=DummyLLM(), retriever=DummyRetriever())
    marcas = pipe.warmup()

    assert chamadas == ["emb", "bm25", "llm"]
    assert "bm25_s" in marcas
