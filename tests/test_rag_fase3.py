"""Testes unitários para as melhorias da Fase 3 da pipeline RAG."""
from __future__ import annotations

from dataclasses import replace

from epidemai.core.config import Settings
from epidemai.rag.geracao.contexto import build_context
from epidemai.rag.recuperacao.retriever import SearchHit


def test_settings_fase3_defaults(monkeypatch) -> None:
    s = Settings()
    assert s.pool_dedup_jaccard == 0.65
    assert s.fusao_convexa_alpha == 0.55
    assert s.rerank_pool_max == 16
    assert s.coerencia_agravo_penalidade == 3.5
    assert s.expandir_vizinhos is True
    assert s.adaptive_k_gap == 6.0

    monkeypatch.setenv("EPIDEMAI_FUSAO_CONVEXA_ALPHA", "off")
    monkeypatch.setenv("EPIDEMAI_ADAPTIVE_K_GAP", "none")
    s_off = Settings()
    assert s_off.fusao_convexa_alpha is None
    assert s_off.adaptive_k_gap is None


def test_coerencia_agravo_penaliza_capitulo_estranho_quando_agravo_citado(retriever, monkeypatch) -> None:
    caps = [
        ("Escorpionismo",),
        ("Oncocercose",),
        ("Esporotricose",),
    ]
    rows_ordem = [(10, "Oncocercose"), (11, "Esporotricose"), (12, "Escorpionismo")]

    class MockCur:
        def __init__(self, data):
            self._data = data

        def fetchall(self):
            return self._data

        def __iter__(self):
            return iter(self._data)

    def fake_execute(sql, params=()):
        if "DISTINCT capitulo" in sql:
            return MockCur(caps)
        return MockCur([r for r in rows_ordem if r[0] in params])

    monkeypatch.setattr(retriever, "db", type("MockDB", (), {"execute": staticmethod(fake_execute)})())
    retriever.cfg = replace(retriever.cfg, coerencia_agravo_penalidade=3.5)

    ce_scores = {10: 7.1, 11: 6.9, 12: 5.1}
    nova_ordem, ajustados = retriever._aplicar_coerencia_agravo(
        "Como se diagnostica escorpionismo?", [10, 11, 12], ce_scores
    )
    assert nova_ordem[0] == 12
    assert ajustados[10] == 7.1 - 3.5

    ordem_neutro, _ = retriever._aplicar_coerencia_agravo(
        "Qual o prazo de notificação?", [10, 11, 12], ce_scores
    )
    assert ordem_neutro == [10, 11, 12]


def test_expandir_vizinhos_adjacentes_puxa_mesma_secao(retriever, monkeypatch) -> None:
    retriever._emb_model = object()
    retriever.cfg = replace(retriever.cfg, expandir_vizinhos=True)
    rows = [
        (120, "G1", "COVID-19", "2.10 CONDIÇÕES PÓS-COVID", 0),
        (121, "G1", "COVID-19", "2.10 CONDIÇÕES PÓS-COVID › DEFINIÇÃO DE CASO*", 0),
        (119, "G1", "OUTRO", "OUTRA SEÇÃO", 0),
    ]
    monkeypatch.setattr(
        retriever,
        "db",
        type("MockDB", (), {"execute": lambda _s, _sql, params: [r for r in rows if r[0] in params]})(),
    )
    scores = {120: 6.1}
    res = retriever._expandir_vizinhos_adjacentes([120], scores, denso_top=[])
    assert res == [120, 121]
    assert scores[121] == 6.1 - 0.15


def test_adaptive_k_corta_por_gap_e_preserva_blocos_proximos() -> None:
    h1 = SearchHit(1, 0.9, "T1", "C", "Texto principal relevante.", "G", "C", "T1", rerank_score=8.0)
    h2 = SearchHit(2, 0.5, "T2", "C", "Texto fraco distante.", "G", "C", "T2", rerank_score=1.5)
    _, blocos_corte = build_context([h1, h2], adaptive_k_gap=4.5)
    assert [b.chunk_id for b in blocos_corte] == [1]

    h2_prox = SearchHit(2, 0.8, "T2", "C", "Texto complementar próximo.", "G", "C", "T2", rerank_score=6.2)
    h3_prox = SearchHit(3, 0.7, "T3", "C", "Outro texto próximo.", "G", "C", "T3", rerank_score=5.8)
    _, blocos_mantidos = build_context([h1, h2_prox, h3_prox], adaptive_k_gap=4.5)
    assert [b.chunk_id for b in blocos_mantidos] == [1, 2, 3]


def test_buscar_pool_convexo_respeita_rerank_pool_max(retriever) -> None:
    retriever._emb_model = object()
    retriever.cfg = replace(retriever.cfg, fusao_convexa_alpha=0.55, rerank_enabled=True, rerank_pool_max=3)
    pool, score, _ = retriever._buscar_pool_convexo("dengue febre", 5, 2, None, None)
    assert len(pool) <= 3
    assert all(isinstance(v, float) for v in score.values())
