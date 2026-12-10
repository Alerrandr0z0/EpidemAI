"""Testes unitários e de integração da evolução estrutural v6.0 (generalização NLU)."""
from __future__ import annotations

import pytest

from epidemai.nlu.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
)
from epidemai.nlu.decodificacao_nlu import (
    PoliticaSeletivaNLU,
    aplicar_politica_seletiva,
)
from experiments.dataset_analitico.avaliacao_nlu_unificado import calibrar_politica_seletiva


def _anotacao(uid: str, texto: str, componentes: list[tuple[str, str]]) -> AnotacaoNLU:
    comps: list[ComponenteNLU] = []
    pos = 0
    for idx, (sub, dec) in enumerate(componentes):
        ini = texto.index(sub, pos)
        fim = ini + len(sub)
        pos = fim
        comps.append(
            ComponenteNLU(
                id=f"c{idx}",
                trecho=Trecho(fonte="pergunta", inicio=ini, fim=fim, texto=sub),
                decisao=dec,  # type: ignore[arg-type]
                depende_de=[],
            )
        )
    return AnotacaoNLU(
        versao="2.0.0",
        id=uid,
        familia_id=f"fam_{uid}",
        entrada=EntradaNLU(pergunta=texto, historico=[]),
        componentes=comps,
        esclarecimento=None,
    )


def test_politica_seletiva_preserva_classes_seguras_sem_afetar_legado() -> None:
    pol_legado = PoliticaSeletivaNLU(limiar_confianca=0.8, max_componentes_aceitos=2)
    assert "preservar_classes_seguras_baixa_confianca" not in pol_legado.model_dump(exclude_none=True)

    anot_fe = _anotacao("fe1", "qual receita de bolo", [("qual receita de bolo", "fora_escopo")])
    _, meta_legado = aplicar_politica_seletiva(anot_fe, confianca_cadeia=0.3, politica=pol_legado)
    assert meta_legado["aceito_seletivo"] is False
    assert meta_legado["motivo_roteamento"] == "baixa_confianca"

    pol_segura = PoliticaSeletivaNLU(
        limiar_confianca=0.8,
        max_componentes_aceitos=2,
        tau_mahalanobis=3.0,
        preservar_classes_seguras_baixa_confianca=True,
    )
    assert pol_segura.model_dump(exclude_none=True)["preservar_classes_seguras_baixa_confianca"] is True

    for dec in ("fora_escopo", "nao_respondível", "clarificar"):
        anot = _anotacao(f"ok_{dec}", "consulta teste", [("consulta teste", dec)])
        pred_out, meta = aplicar_politica_seletiva(
            anot, confianca_cadeia=0.3, politica=pol_segura, distancia_mahalanobis=1.0
        )
        assert meta["aceito_seletivo"] is True
        assert meta["motivo_roteamento"] == "aceito"
        assert pred_out.componentes[0].decisao == dec

        _, meta_ood = aplicar_politica_seletiva(
            anot, confianca_cadeia=0.99, politica=pol_segura, distancia_mahalanobis=4.5
        )
        assert meta_ood["aceito_seletivo"] is False
        assert meta_ood["motivo_roteamento"] == "mahalanobis_ood"

    for dec in ("executar", "documental"):
        anot = _anotacao(f"act_{dec}", "consulta teste", [("consulta teste", dec)])
        ajustada, meta = aplicar_politica_seletiva(
            anot, confianca_cadeia=0.3, politica=pol_segura, distancia_mahalanobis=1.0
        )
        assert meta["aceito_seletivo"] is False
        assert meta["motivo_roteamento"] == "baixa_confianca"
        assert ajustada.componentes[0].decisao == "clarificar"

    anot_mista = _anotacao(
        "mista",
        "casos dengue 2024 e receita bolo",
        [("casos dengue 2024", "executar"), ("receita bolo", "fora_escopo")],
    )
    _, meta_mista = aplicar_politica_seletiva(
        anot_mista, confianca_cadeia=0.3, politica=pol_segura, distancia_mahalanobis=1.0
    )
    assert meta_mista["aceito_seletivo"] is False
    assert meta_mista["motivo_roteamento"] == "baixa_confianca"

    anot_excesso = _anotacao(
        "exc",
        "um dois tres",
        [("um", "clarificar"), ("dois", "fora_escopo"), ("tres", "nao_respondível")],
    )
    _, meta_exc = aplicar_politica_seletiva(anot_excesso, confianca_cadeia=0.9, politica=pol_segura)
    assert meta_exc["aceito_seletivo"] is False
    assert meta_exc["motivo_roteamento"] == "excesso_componentes"

    with pytest.raises(ValueError, match="preservar_classes_seguras_baixa_confianca"):
        PoliticaSeletivaNLU(preservar_classes_seguras_baixa_confianca="sim")  # type: ignore[arg-type]


def test_calibrar_politica_seletiva_com_max_comp_4_e_classes_seguras() -> None:
    o1 = _anotacao("o1", "a e b e c", [("a", "executar"), ("b", "executar"), ("c", "executar")])
    p1 = o1
    o2 = _anotacao("o2", "receita bolo", [("receita bolo", "fora_escopo")])
    p2 = o2
    o3 = _anotacao("o3", "troponina uti", [("troponina uti", "nao_respondível")])
    p3 = _anotacao("o3", "troponina uti", [("troponina uti", "executar")])  # execução indevida se conf >= tau

    res = calibrar_politica_seletiva(
        [o1, o2, o3],
        [p1, p2, p3],
        [0.92, 0.35, 0.45],
        risco_maximo_indevidas=0.05,
        candidatos_tau=(0.5, 0.8),
        candidatos_max_comp=(4,),
        criterio_indevidas="estrito",
        preservar_classes_seguras_baixa_confianca=True,
    )
    assert res["criterios_atendidos"] is True
    pol = res["politica_selecionada"]
    assert pol["max_componentes_aceitos"] == 4
    assert pol["preservar_classes_seguras_baixa_confianca"] is True
    assert res["resumo_selecionado"]["aceitos"] == 2
    assert res["resumo_selecionado"]["execucoes_indevidas_aceitos"] == 0
