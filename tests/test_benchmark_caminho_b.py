"""Testes offline de integridade do benchmark Etapa 0 do Caminho B."""

from __future__ import annotations

from types import SimpleNamespace

from experiments.nlu_caminho_b.auditar_disjuncao import auditar
from experiments.nlu_caminho_b.avaliar_baselines import agregar_resultados_nlu
from experiments.nlu_caminho_b.catalogos import listar_catalogos
from experiments.nlu_caminho_b.dados_benchmark import CASOS_BENCHMARK


def test_catalogos_validos() -> None:
    cats = listar_catalogos()
    assert set(cats) == {"cat_srag_minimo", "cat_multi_vigilancia_formal", "cat_multi_vigilancia_conciso"}
    assert len(cats["cat_srag_minimo"].operacoes) == 1
    assert len(cats["cat_multi_vigilancia_formal"].operacoes) == 4
    assert len(cats["cat_multi_vigilancia_conciso"].operacoes) == 4


def test_auditoria_benchmark_180_sem_colisoes() -> None:
    rel = auditar()
    assert rel["aprovado"] is True, rel["erros"]
    assert rel["total_casos"] == 180
    assert all(v == 30 for v in rel["por_estrato"].values())
    assert all(v == 90 for v in rel["por_catalogo"].values())
    assert rel["e2_menciona_escopo_fixo"] >= 8
    assert all(v == 0 for v in rel["colisoes"].values())


def test_agregador_baseline_com_preditor_fake() -> None:
    def pred_fake(pergunta: str) -> SimpleNamespace:
        dec = "documental" if "sarampo" in pergunta.lower() else "executar"
        return SimpleNamespace(
            esclarecimento=None,
            componentes=[SimpleNamespace(decisao=dec)],
        )

    res = agregar_resultados_nlu(list(CASOS_BENCHMARK[:20]), pred_fake, warmup=1)
    assert res["n"] == 20
    assert res["latencia_cpu_ms"]["p50"] >= 0.0
    assert sum(res["matriz_estrato_decisao"]["E1_documental"].values()) == 20
