"""Testes unitários para as melhorias da Fase 3 da pipeline RAG."""
from __future__ import annotations

from dataclasses import replace

from epidemai.core.config import Settings


def test_settings_fase3_defaults() -> None:
    s = Settings()
    assert s.pool_dedup_jaccard == 0.65
    assert s.fusao_convexa_alpha == 0.65
    assert s.coerencia_agravo_penalidade_convexo == 0.25
    assert s.expandir_vizinhos is True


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
    retriever.cfg = replace(retriever.cfg, coerencia_agravo_penalidade_convexo=0.25)

    scores = {10: 0.90, 11: 0.85, 12: 0.70}
    nova_ordem, ajustados = retriever._aplicar_coerencia_agravo(
        "Como se diagnostica escorpionismo?", [10, 11, 12], scores
    )
    assert nova_ordem[0] == 12
    assert ajustados[10] == 0.90 - 0.25

    ordem_neutro, _ = retriever._aplicar_coerencia_agravo(
        "Qual o prazo de notificação?", [10, 11, 12], scores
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
    scores = {120: 0.9}
    res = retriever._expandir_vizinhos_adjacentes([120], scores, denso_top=[])
    assert res == [120, 121]
    assert scores[121] == 0.9 - 0.15


def test_buscar_pool_convexo_respeita_top_k_pool(retriever) -> None:
    retriever._emb_model = object()
    retriever.cfg = replace(retriever.cfg, fusao_convexa_alpha=0.55, top_k_pool=3)
    pool, score, _ = retriever._buscar_pool_convexo("dengue febre", 5, None)
    assert len(pool) <= 3
    assert all(isinstance(v, float) for v in score.values())
