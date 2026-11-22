"""Testes unitários do pipeline de varredura limpa e migração em 4 estratos K4->K5 (ADR-007)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dataset_analitico.migracao_semantica_v7 import (
    _decisao_efetiva_componente,
    executar_oof_limpo_agrupado,
    materializar_estratos_v7,
    verificar_citacoes_literais,
)
from dataset_analitico.schema_desenho_v7 import carregar_e_validar_desenho
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho


def test_oof_limpo_agrupado_e_citacoes_literais() -> None:
    comps = []
    emb = {}
    for i in range(12):
        dec = "executar" if i < 6 else "clarificar"
        txt = f"Texto componente {i} sem token artificial"
        comps.append(
            {
                "chave": f"a_{i}|c0",
                "anotacao_id": f"a_{i}",
                "familia_id": f"fam_{i // 2}",
                "componente_id": "c0",
                "decisao_k4": dec,
                "texto": txt,
                "pergunta": txt,
                "tem_historico": (i % 2 == 0),
            },
        )
        v = np.zeros(8, dtype=np.float32)
        v[0 if dec == "executar" else 1] = 1.0
        emb[txt] = v
    res = executar_oof_limpo_agrupado(comps, emb, n_splits=3)
    assert len(res) == 12
    assert all("oof_pred" in r and "p_oof_k4" in r for r in res)

    recs = [{"idx": 10}, {"idx": 20}]
    assert verificar_citacoes_literais([10], recs) is True
    assert verificar_citacoes_literais([], recs) is False
    assert verificar_citacoes_literais([99], recs) is False


def test_quatro_estratos_e_planos_milp(tmp_path: Path) -> None:
    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))

    def _mk(aid: str, fid: str, txt: str, dec: str) -> AnotacaoNLU:
        return AnotacaoNLU(
            versao="2.0.0",
            id=aid,
            familia_id=fid,
            entrada=EntradaNLU(pergunta=f"{txt}?", historico=[]),
            componentes=[ComponenteNLU(id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=len(txt), texto=txt), decisao=dec, depende_de=[])],
            esclarecimento=None,
        )

    a1 = _mk("v6_1", "f1", "Quantos casos em 2024", "executar")
    a2 = _mk("v6_2", "f2", "Qual a definicao de caso suspeito de dengue", "clarificar")
    a3 = _mk("v6_3", "f3", "Por que o posto fechou hoje", "clarificar")
    a4 = _mk("v6_4", "f4", "Caso indefinido sem evidencia", "clarificar")

    rows = [
        {"chave": "v6_1|c0", "decisao_k4": "executar", "divergente_oof": False},
        {"chave": "v6_2|c0", "decisao_k4": "clarificar", "divergente_oof": True},
        {"chave": "v6_3|c0", "decisao_k4": "clarificar", "divergente_oof": True},
        {"chave": "v6_4|c0", "decisao_k4": "clarificar", "divergente_oof": True},
    ]
    cache_rev = {
        "v6_2|c0": {"chave": "v6_2|c0", "votos": {"juiz_1": "documental", "juiz_2": "documental"}},
        "v6_3|c0": {"chave": "v6_3|c0", "votos": {"juiz_1": "nao_respondível", "juiz_2": "nao_respondível"}},
        "v6_4|c0": {"chave": "v6_4|c0", "votos": {"juiz_1": "documental", "juiz_2": "clarificar"}},
    }
    verif_doc = {"v6_2|c0": {"suportado": True}}

    assert _decisao_efetiva_componente(rows[0], cache_rev, verif_doc)[0] == "estrato_1_consenso_k4"
    assert _decisao_efetiva_componente(rows[1], cache_rev, verif_doc)[0] == "estrato_2_descoberta_documental"
    assert _decisao_efetiva_componente(rows[2], cache_rev, verif_doc)[0] == "estrato_3_reclassificacao_k4"
    assert _decisao_efetiva_componente(rows[3], cache_rev, verif_doc)[0] == "estrato_4_ambiguo"

    aud = materializar_estratos_v7(
        anotacoes_v6=[a1, a2, a3, a4],
        componentes_oof=rows,
        cache_revisao=cache_rev,
        verif_doc=verif_doc,
        desenho=desenho,
        pasta_saida=tmp_path,
    )
    assert aud["estratos_por_item"]["estrato_1_consenso_k4"] == 1
    assert aud["estratos_por_item"]["estrato_2_descoberta_documental"] == 1
    assert aud["estratos_por_item"]["estrato_3_reclassificacao_k4"] == 1
    assert aud["estratos_por_item"]["estrato_4_ambiguo"] == 1
    assert (tmp_path / "plano_testemunha_base.json").is_file()
    assert (tmp_path / "plano_testemunha_estrato3.json").is_file()
    amb = [json.loads(l) for l in (tmp_path / "conjunto_ambiguo_v6.jsonl").read_text().splitlines() if l.strip()]
    assert [x["id"] for x in amb] == ["v6_4"]
