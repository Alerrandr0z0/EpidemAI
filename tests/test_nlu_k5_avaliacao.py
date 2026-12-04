"""Conformance E0 usando apenas fixtures públicas e anotações reais."""

import json
from pathlib import Path

import pytest

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU
from epidemai.nlu.decodificacao_nlu import PoliticaSeletivaNLU
from dataset_analitico.avaliacao_nlu_unificado import (
    _eh_execucao_indevida,
    avaliar_indices,
    avaliar_pedidos,
    avaliar_seletivo_e_estratos,
    calibrar_politica_seletiva,
)


CASOS = json.loads(
    (Path(__file__).parents[1] / "data/dataset_analitico/nlu_unificado/v7/casos_perda_seletiva.json").read_text()
)["casos"]
TEXTO = "á b z"


def anotacao(grafo, *, prefixo="ouro", versao="2.0.0"):
    componentes = []
    for chave, valor in (grafo or {}).items():
        inicio = {"a": 0, "b": 2, "z": 4}[chave]
        componentes.append({
            "id": prefixo + chave,
            "trecho": {"fonte": "pergunta", "inicio": inicio, "fim": inicio + 1,
                       "texto": TEXTO[inicio:inicio + 1]},
            "decisao": valor["decisao"],
            "depende_de": [prefixo + d for d in valor["deps"]],
        })
    return AnotacaoNLU.model_validate({
        "versao": versao, "id": prefixo, "familia_id": prefixo,
        "entrada": {"pergunta": TEXTO, "historico": []},
        "componentes": componentes,
        "esclarecimento": None if componentes else "Falha explícita.",
    })


@pytest.mark.parametrize("caso", CASOS, ids=lambda c: c["id"])
def test_conformance_e0(caso):
    ouro = anotacao(caso["ouro"])
    previsto = anotacao(caso["previsto"], prefixo="renomeado") if caso["previsto"] is not None else None
    assert _eh_execucao_indevida(ouro, previsto or anotacao(None)) is caso["esperado"]["indevida"]
    resultado = avaliar_indices([ouro], [previsto])
    assert resultado["secundario"]["canonico"]["cadeia_exata"]["acertos"] == int(not caso["esperado"]["cadeia_errada"])
    assert resultado["secundario"]["cadeia_exata"]["total"] == 1
    if previsto is not None:
        seletivo = avaliar_seletivo_e_estratos(
            [ouro], [previsto], confiancas=[1.0 if caso["aceito"] else 0.0],
            politica=PoliticaSeletivaNLU(limiar_confianca=0.5),
        )["seletivo"]
        assert seletivo["aceitos"] == int(caso["aceito"])
        assert seletivo["execucoes_indevidas_aceitos"] == int(caso["aceito"] and caso["esperado"]["indevida"])


def test_zero_aceitos_e_reprovacao_sem_promover_menos_ruim():
    ouro = anotacao({"a": {"decisao": "clarificar", "deps": []}})
    previsto = anotacao({"a": {"decisao": "documental", "deps": []}})
    res = avaliar_seletivo_e_estratos(
        [ouro], [previsto], confiancas=[0.0],
        politica=PoliticaSeletivaNLU(limiar_confianca=0.5),
    )["seletivo"]
    assert res["taxa_indevidas_aceitos"] is None
    assert res["risco_cadeia_aceitos"] is None
    calibrado = calibrar_politica_seletiva([ouro], [previsto], [1.0])
    assert calibrado["criterios_atendidos"] is False
    assert calibrado["politica_selecionada"] is None
    assert calibrado["resumo_selecionado"] is None


@pytest.mark.parametrize("decisao", ["clarificar", "fora_escopo", "nao_respondível", "documental"])
def test_aceitacao_nao_significa_execucao(decisao):
    item = anotacao({"a": {"decisao": decisao, "deps": []}})
    res = avaliar_seletivo_e_estratos(
        [item], [item], confiancas=[1.0], politica=PoliticaSeletivaNLU()
    )
    assert res["seletivo"]["aceitos"] == 1
    assert list(res["decisoes_componentes"]) == [
        "executar", "clarificar", "fora_escopo", "nao_respondível", "documental",
    ]
    assert res["decisoes_componentes"][decisao]["recall"] == 1.0


def test_unicode_bordas_e_offsets_nao_iou():
    item = anotacao({"a": {"decisao": "documental", "deps": []}}).model_dump()
    item["entrada"]["pergunta"] = " «a\u0301» ; b"
    item["componentes"][0]["trecho"] = {
        "fonte": "pergunta", "inicio": 0, "fim": 6, "texto": " «a\u0301» ",
    }
    ouro = AnotacaoNLU.model_validate(item)
    item["componentes"][0]["id"] = "outro-id"
    item["componentes"][0]["trecho"] = {
        "fonte": "pergunta", "inicio": 2, "fim": 4, "texto": "a\u0301",
    }
    previsto = AnotacaoNLU.model_validate(item)
    assert not _eh_execucao_indevida(ouro, previsto)
    assert avaliar_pedidos([ouro], [previsto])["canonico"]["cadeia_exata"]["acertos"] == 1
    assert avaliar_indices([ouro], [previsto])["primario"]["classes"]["documental"]["recall"] == 1.0
    item["componentes"][0]["trecho"] = {
        "fonte": "pergunta", "inicio": 8, "fim": 9, "texto": "b",
    }
    assert _eh_execucao_indevida(ouro, AnotacaoNLU.model_validate(item))


def test_falha_global_nao_vira_acerto_e_versoes_nao_misturam():
    vazio = anotacao(None)
    res = avaliar_indices([vazio], [None])
    assert res["falhas_tecnicas"] == 1
    for nome in ("cadeia_exata", "cadeia_tolerante", "cadeia_operacional"):
        assert res["secundario"][nome] == {"acertos": 0, "total": 1, "taxa": 0.0}
    assert res["secundario"]["canonico"]["cadeia_exata"]["acertos"] == 0
    with pytest.raises(ValueError, match="versões"):
        avaliar_pedidos([vazio], [anotacao(None, versao="1.0.0")])


def test_k4_preserva_superconjunto_de_dependencias():
    ouro = anotacao({"a": {"decisao": "executar", "deps": []},
                     "b": {"decisao": "executar", "deps": []}}, versao="1.0.0")
    previsto = anotacao({"a": {"decisao": "executar", "deps": []},
                         "b": {"decisao": "executar", "deps": ["a"]}}, versao="1.0.0")
    assert not _eh_execucao_indevida(ouro, previsto)
    assert list(avaliar_pedidos([ouro], [previsto])["decisoes"]) == [
        "executar", "clarificar", "fora_escopo", "nao_respondível",
    ]


def test_ancestral_transitivo_com_decisao_errada():
    ouro = anotacao({"a": {"decisao": "clarificar", "deps": []},
                     "b": {"decisao": "clarificar", "deps": ["a"]},
                     "z": {"decisao": "documental", "deps": ["b"]}})
    previsto = anotacao({"a": {"decisao": "fora_escopo", "deps": []},
                         "b": {"decisao": "clarificar", "deps": ["a"]},
                         "z": {"decisao": "documental", "deps": ["b"]}})
    assert _eh_execucao_indevida(ouro, previsto)


@pytest.mark.parametrize("fallback", ["abster", "clarificar"])
def test_fallback_nao_oculta_bruto_e_conta_pergunta_uma_vez(fallback):
    ouro = anotacao({"a": {"decisao": "clarificar", "deps": []},
                     "b": {"decisao": "clarificar", "deps": []}})
    previsto = anotacao({"a": {"decisao": "documental", "deps": []},
                         "b": {"decisao": "executar", "deps": []}})
    res = avaliar_seletivo_e_estratos(
        [ouro], [previsto], confiancas=[0.0],
        politica=PoliticaSeletivaNLU(limiar_confianca=0.5, acao_fallback=fallback),
    )["seletivo"]
    assert res["total"] == 1
    assert res["aceitos"] == 0
    assert res["execucoes_indevidas_brutas"] == 1
    assert res["execucoes_indevidas_pos_politica"] == 0


def test_operacional_k5_nao_seleciona_politica():
    item = anotacao({"a": {"decisao": "executar", "deps": []}})
    with pytest.raises(ValueError, match="critério estrito"):
        calibrar_politica_seletiva([item], [item], [1.0], criterio_indevidas="operacional")
    classe = avaliar_indices([item], [item])["primario"]["classes"]["executar"]
    assert classe["meta_618_atingida"] is None


@pytest.mark.parametrize("bloqueado", [False, True])
def test_operacional_k5_distingue_bloqueio_e_aresta_transitiva(bloqueado):
    if bloqueado:
        ouro = anotacao({"a": {"decisao": "clarificar", "deps": []},
                         "b": {"decisao": "documental", "deps": ["a"]}})
        previsto = anotacao({"a": {"decisao": "fora_escopo", "deps": []},
                             "b": {"decisao": "documental", "deps": ["a"]}})
    else:
        ouro = anotacao({"a": {"decisao": "executar", "deps": []},
                         "b": {"decisao": "documental", "deps": ["a"]},
                         "z": {"decisao": "documental", "deps": ["b"]}})
        previsto = anotacao({"a": {"decisao": "executar", "deps": []},
                             "b": {"decisao": "documental", "deps": ["a"]},
                             "z": {"decisao": "documental", "deps": ["a", "b"]}})
    res = avaliar_seletivo_e_estratos([ouro], [previsto])["global"]
    assert res["execucoes_indevidas"] == 1
    assert res["execucoes_indevidas_operacionais"] == 0
    if not bloqueado:
        assert res["cadeia_exata"]["acertos"] == 0
        assert res["cadeia_operacional"]["acertos"] == 1


def test_operacional_k5_iou_nao_substitui_matching_estrito():
    dados = anotacao({"a": {"decisao": "documental", "deps": []}}).model_dump()
    dados["entrada"]["pergunta"] = "abcdef"
    dados["componentes"][0]["trecho"] = {
        "fonte": "pergunta", "inicio": 0, "fim": 6, "texto": "abcdef",
    }
    ouro = AnotacaoNLU.model_validate(dados)
    dados["componentes"][0]["trecho"]["fim"] = 5
    dados["componentes"][0]["trecho"]["texto"] = "abcde"
    previsto = AnotacaoNLU.model_validate(dados)
    res = avaliar_seletivo_e_estratos([ouro], [previsto])["global"]
    assert res["execucoes_indevidas"] == 1
    assert res["execucoes_indevidas_operacionais"] == 0
    assert res["cadeia_exata"]["acertos"] == 0
    assert res["cadeia_operacional"]["acertos"] == 1


@pytest.mark.parametrize("campo", ["risco_maximo_indevidas", "risco_maximo_cadeia"])
@pytest.mark.parametrize("valor", [float("nan"), float("inf"), -float("inf"), -0.1, 1.1, True, False, "0.5"])
def test_calibracao_rejeita_tetos_invalidos(campo, valor):
    ouro = anotacao({"a": {"decisao": "clarificar", "deps": []}})
    previsto = anotacao({"a": {"decisao": "documental", "deps": []}})
    with pytest.raises(ValueError, match=campo):
        calibrar_politica_seletiva([ouro], [previsto], [1.0], **{campo: valor})


def test_calibracao_rejeita_none_no_teto_obrigatorio():
    item = anotacao({"a": {"decisao": "executar", "deps": []}})
    with pytest.raises(ValueError, match="risco_maximo_indevidas"):
        calibrar_politica_seletiva([item], [item], [1.0], risco_maximo_indevidas=None)


@pytest.mark.parametrize("versao", ["1.0.0", "2.0.0"])
@pytest.mark.parametrize("teto", [0, 0.0, 1, 1.0])
@pytest.mark.parametrize("teto_cadeia", [None, 0, 1.0])
def test_calibracao_aceita_limites_validos(versao, teto, teto_cadeia):
    item = anotacao({"a": {"decisao": "executar", "deps": []}}, versao=versao)
    res = calibrar_politica_seletiva(
        [item], [item], [1.0], risco_maximo_indevidas=teto,
        risco_maximo_cadeia=teto_cadeia, candidatos_tau=(0.5,), candidatos_max_comp=(1,),
    )
    assert res["criterios_atendidos"] is True
    assert res["resumo_selecionado"]["aceitos"] == 1
