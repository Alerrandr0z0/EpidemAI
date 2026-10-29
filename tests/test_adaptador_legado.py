"""
TESTES DO ADAPTADOR LEGADO Consulta v0.1 <-> QuerySpec
======================================================
Valida a paridade semântica e funcional entre o contrato legado Consulta v0.1
e a nova especificação composicional QuerySpec v1.0.0.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import pytest

from epidemai.config import settings
from epidemai.consulta import (
    Consulta,
    DimensaoID,
    Filtros,
    MetricaID,
    Ordenacao,
    Periodo,
    executar_consulta_local,
)
from epidemai.adaptador_legado import (
    converter_consulta_para_query_spec,
    executar_consulta_via_query_spec,
)

DB = settings.srag_db
BASE_DIR = Path(__file__).resolve().parent.parent
GOLD_DATA_PATH = BASE_DIR / "data" / "perguntas_ouro_dados.json"


def test_adaptador_letalidade_encerrados():
    c = Consulta(metrica=MetricaID.LETALIDADE_ENCERRADOS)
    spec = converter_consulta_para_query_spec(c)
    assert spec.medida.tipo == "razao"
    assert spec.medida.numerador is not None
    assert spec.medida.numerador.operador == "="
    assert spec.medida.numerador.campo == "EVOLUCAO"
    assert spec.medida.numerador.valor == 2
    assert spec.medida.denominador is not None
    assert spec.medida.denominador.operador == "em"
    assert spec.medida.denominador.campo == "EVOLUCAO"
    assert spec.medida.denominador.valor == [1, 2]
    assert spec.medida.unidade == "%"

    res = executar_consulta_via_query_spec(c, DB)
    assert abs(res["valor"] - 29.15) < 0.05
    assert res["numerador"]["valor"] == 688
    assert res["denominador"]["valor"] == 2360


def test_conversao_todas_metricas_legadas():
    # 1. CASOS_NOTIFICADOS
    spec = converter_consulta_para_query_spec(Consulta(metrica=MetricaID.CASOS_NOTIFICADOS))
    assert spec.medida.tipo == "contagem"

    # 2. CASOS_CONFIRMADOS
    spec = converter_consulta_para_query_spec(Consulta(metrica=MetricaID.CASOS_CONFIRMADOS))
    assert spec.medida.tipo == "contagem_condicional"
    assert spec.medida.condicao.campo == "CLASSI_FIN"
    assert spec.medida.condicao.operador == "em"
    assert spec.medida.condicao.valor == [1, 5]

    # 3. OBITOS_TOTAIS
    spec = converter_consulta_para_query_spec(Consulta(metrica=MetricaID.OBITOS_TOTAIS))
    assert spec.medida.tipo == "contagem_condicional"
    assert spec.medida.condicao.campo == "EVOLUCAO"
    assert spec.medida.condicao.operador == "="
    assert spec.medida.condicao.valor == 2

    # 4. INTERNACOES_UTI
    spec = converter_consulta_para_query_spec(Consulta(metrica=MetricaID.INTERNACOES_UTI))
    assert spec.medida.tipo == "contagem_condicional"
    assert spec.medida.condicao.campo == "UTI"
    assert spec.medida.condicao.operador == "="
    assert spec.medida.condicao.valor == 1

    # 5. HOSPITALIZACOES_TOTAIS
    spec = converter_consulta_para_query_spec(Consulta(metrica=MetricaID.HOSPITALIZACOES_TOTAIS))
    assert spec.medida.tipo == "contagem_condicional"
    assert spec.medida.condicao.campo == "HOSPITAL"
    assert spec.medida.condicao.operador == "="
    assert spec.medida.condicao.valor == 1

    # 6. SUPORTE_VENTILATORIO
    spec = converter_consulta_para_query_spec(Consulta(metrica=MetricaID.SUPORTE_VENTILATORIO))
    assert spec.medida.tipo == "contagem_condicional"
    assert spec.medida.condicao.campo == "SUPORT_VEN"
    assert spec.medida.condicao.operador == "em"
    assert spec.medida.condicao.valor == [1, 2]

    # 7. LETALIDADE_NOTIFICADOS
    spec = converter_consulta_para_query_spec(Consulta(metrica=MetricaID.LETALIDADE_NOTIFICADOS))
    assert spec.medida.tipo == "razao"
    assert spec.medida.numerador.campo == "EVOLUCAO"
    assert spec.medida.numerador.operador == "="
    assert spec.medida.numerador.valor == 2
    assert spec.medida.denominador is None
    assert spec.medida.unidade == "%"

    # 8. TAXA_UTI_HOSPITALIZADOS
    spec = converter_consulta_para_query_spec(Consulta(metrica=MetricaID.TAXA_UTI_HOSPITALIZADOS))
    assert spec.medida.tipo == "razao"
    assert spec.medida.numerador.campo == "UTI"
    assert spec.medida.numerador.operador == "="
    assert spec.medida.numerador.valor == 1
    assert spec.medida.denominador.campo == "HOSPITAL"
    assert spec.medida.denominador.operador == "="
    assert spec.medida.denominador.valor == 1
    assert spec.medida.unidade == "%"


def test_conversao_filtros_completos():
    c = Consulta(
        metrica=MetricaID.CASOS_NOTIFICADOS,
        filtros=Filtros(
            anos_epi=[2022, 2023],
            bairros=["CENTRO"],
            classi_fin=[1, 5],
            gravidade=["uti", "internacao", "ventilacao"],
            sexo="F",
            faixa_etaria="idoso_60_mais",
        ),
        dimensoes=[DimensaoID.ANO_EPI, DimensaoID.BAIRRO],
        ordenacao=Ordenacao(campo="valor", direcao="asc"),
        limite=10,
    )
    spec = converter_consulta_para_query_spec(c)

    campos_filtros = {f.campo for f in spec.filtros}
    assert "ano_epi" in campos_filtros
    assert "bairro" in campos_filtros
    assert "classi_fin" in campos_filtros
    assert "UTI" in campos_filtros
    assert "HOSPITAL" in campos_filtros
    assert "SUPORT_VEN" in campos_filtros
    assert "sexo" in campos_filtros

    assert spec.idade is not None
    assert spec.idade.operador == "maior_igual"
    assert spec.idade.valor == 60
    assert spec.idade.unidade == "anos"

    assert len(spec.dimensoes) == 2
    assert spec.dimensoes[0].campo == "ano_epi"
    assert spec.dimensoes[1].campo == "bairro"

    assert spec.ordenacao is not None
    assert spec.ordenacao.campo == "valor"
    assert spec.ordenacao.direcao == "asc"
    assert spec.limite == 10
    assert spec.proveniencia_intencao.via == "adaptador_legado"


def test_conversao_filtros_idade():
    # menor_2
    c1 = Consulta(metrica=MetricaID.CASOS_NOTIFICADOS, filtros=Filtros(faixa_etaria="menor_2"))
    spec1 = converter_consulta_para_query_spec(c1)
    assert spec1.idade.operador == "menor"
    assert spec1.idade.valor == 2
    assert spec1.idade.unidade == "anos"

    # idade_anos exato
    c2 = Consulta(metrica=MetricaID.CASOS_NOTIFICADOS, filtros=Filtros(idade_anos=45))
    spec2 = converter_consulta_para_query_spec(c2)
    assert spec2.idade.operador == "exato"
    assert spec2.idade.valor == 45
    assert spec2.idade.unidade == "anos"

    # idade_min e idade_max (entre)
    c3 = Consulta(metrica=MetricaID.CASOS_NOTIFICADOS, filtros=Filtros(idade_min=20, idade_max=30))
    spec3 = converter_consulta_para_query_spec(c3)
    assert spec3.idade.operador == "entre"
    assert spec3.idade.valor == 20
    assert spec3.idade.valor_ate == 30
    assert spec3.idade.unidade == "anos"

    # apenas idade_min
    c4 = Consulta(metrica=MetricaID.CASOS_NOTIFICADOS, filtros=Filtros(idade_min=18))
    spec4 = converter_consulta_para_query_spec(c4)
    assert spec4.idade.operador == "maior_igual"
    assert spec4.idade.valor == 18
    assert spec4.idade.unidade == "anos"

    # apenas idade_max
    c5 = Consulta(metrica=MetricaID.CASOS_NOTIFICADOS, filtros=Filtros(idade_max=12))
    spec5 = converter_consulta_para_query_spec(c5)
    assert spec5.idade.operador == "menor_igual"
    assert spec5.idade.valor == 12
    assert spec5.idade.unidade == "anos"


def test_conversao_periodo():
    c = Consulta(
        metrica=MetricaID.CASOS_NOTIFICADOS,
        filtros=Filtros(
            periodo=Periodo(
                de=dt.date(2023, 1, 1),
                ate=dt.date(2023, 6, 30),
                base="notificacao",
            )
        ),
    )
    spec = converter_consulta_para_query_spec(c)
    assert spec.tempo is not None
    assert spec.tempo.campo == "DT_NOTIFIC"
    assert spec.tempo.de == dt.date(2023, 1, 1)
    assert spec.tempo.ate == dt.date(2023, 6, 30)


@pytest.mark.skipif(not DB.exists(), reason="Banco SRAG não encontrado")
def test_paridade_taxas_com_dimensoes():
    """Valida paridade exata para métricas de taxa/proporção agrupadas por dimensões."""
    consultas_taxas = [
        Consulta(
            metrica=MetricaID.LETALIDADE_ENCERRADOS,
            dimensoes=[DimensaoID.ANO_EPI],
        ),
        Consulta(
            metrica=MetricaID.LETALIDADE_NOTIFICADOS,
            dimensoes=[DimensaoID.SEXO],
        ),
        Consulta(
            metrica=MetricaID.TAXA_UTI_HOSPITALIZADOS,
            dimensoes=[DimensaoID.ANO_EPI],
        ),
    ]

    for c in consultas_taxas:
        res_leg = executar_consulta_local(c, DB, hoje=dt.date(2026, 1, 10))
        res_ad = executar_consulta_via_query_spec(c, DB, hoje=dt.date(2026, 1, 10))

        assert res_ad["selo"] == res_leg["selo"], f"Selo divergente para {c.metrica}"
        assert res_ad["valor"] is None
        assert res_ad["numerador"] is None
        assert res_ad["denominador"] is None
        assert res_ad["motivo"] == res_leg["motivo"]

        assert res_ad["serie"] is not None
        assert len(res_ad["serie"]) == len(res_leg["serie"])
        for item_ad, item_leg in zip(res_ad["serie"], res_leg["serie"]):
            assert item_ad == item_leg


@pytest.mark.skipif(not DB.exists(), reason="Banco SRAG não encontrado")
def test_paridade_execucao_consulta_local_vs_adaptador():
    """Compara o resultado retornado por executar_consulta_local e executar_consulta_via_query_spec."""
    consultas_teste = [
        Consulta(metrica=MetricaID.CASOS_NOTIFICADOS),
        Consulta(metrica=MetricaID.CASOS_CONFIRMADOS),
        Consulta(metrica=MetricaID.OBITOS_TOTAIS),
        Consulta(metrica=MetricaID.INTERNACOES_UTI),
        Consulta(metrica=MetricaID.HOSPITALIZACOES_TOTAIS),
        Consulta(metrica=MetricaID.SUPORTE_VENTILATORIO),
        Consulta(metrica=MetricaID.LETALIDADE_ENCERRADOS),
        Consulta(metrica=MetricaID.LETALIDADE_NOTIFICADOS),
        Consulta(metrica=MetricaID.TAXA_UTI_HOSPITALIZADOS),
        Consulta(metrica=MetricaID.CASOS_NOTIFICADOS, dimensoes=[DimensaoID.ANO_EPI]),
        Consulta(
            metrica=MetricaID.CASOS_NOTIFICADOS,
            dimensoes=[DimensaoID.ZONA],
            ordenacao=Ordenacao(campo="valor", direcao="desc"),
        ),
        Consulta(
            metrica=MetricaID.CASOS_NOTIFICADOS,
            filtros=Filtros(bairros=["CENTRO"], sexo="F"),
        ),
        Consulta(
            metrica=MetricaID.LETALIDADE_ENCERRADOS,
            filtros=Filtros(anos_epi=[2022]),
        ),
    ]

    for c in consultas_teste:
        res_legado = executar_consulta_local(c, DB, hoje=dt.date(2026, 1, 10))
        res_adaptado = executar_consulta_via_query_spec(c, DB, hoje=dt.date(2026, 1, 10))

        assert res_adaptado["selo"] == res_legado["selo"], f"Selo divergente para {c.metrica}"
        assert res_adaptado["valor"] == res_legado["valor"], f"Valor divergente para {c.metrica}"

        if res_legado.get("numerador") is not None:
            assert res_adaptado["numerador"]["valor"] == res_legado["numerador"]["valor"]

        if res_legado.get("denominador") is not None:
            assert res_adaptado["denominador"]["valor"] == res_legado["denominador"]["valor"]

        if res_legado.get("serie") is not None:
            assert len(res_adaptado["serie"]) == len(res_legado["serie"])
            for item_ad, item_leg in zip(res_adaptado["serie"], res_legado["serie"]):
                for k in item_leg:
                    assert item_ad[k] == item_leg[k]


@pytest.mark.skipif(not DB.exists(), reason="Banco SRAG não encontrado")
def test_paridade_denominador_zero_e_motivo():
    c_zero = Consulta.from_dict({
        "metrica": "letalidade_encerrados",
        "filtros": {"classi_fin": [4], "anos_epi": [2026]},
    })
    res_leg = executar_consulta_local(c_zero, DB, hoje=dt.date(2026, 1, 10))
    res_ad = executar_consulta_via_query_spec(c_zero, DB, hoje=dt.date(2026, 1, 10))

    assert res_ad["valor"] is None
    assert res_ad["selo"] == "SEM_RESPOSTA"
    assert res_ad["motivo"] == res_leg["motivo"]
    assert any(a["codigo"] == "denominador_zero" for a in res_ad["avisos"])


@pytest.mark.skipif(not DB.exists() or not GOLD_DATA_PATH.exists(), reason="Banco SRAG ou perguntas ouro não encontrados")
def test_paridade_30_perguntas_ouro_com_adaptador():
    with GOLD_DATA_PATH.open(encoding="utf-8") as fh:
        perguntas = json.load(fh)

    for p in perguntas:
        q_id = p["id"]
        consulta_dict = p["consulta_esperada"]
        esperado = p["resultado_esperado"]

        c = Consulta.from_dict(consulta_dict)
        res = executar_consulta_via_query_spec(c, DB, hoje=dt.date(2026, 1, 10))

        if "serie" in esperado:
            serie_obtida = res.get("serie", [])
            assert len(serie_obtida) == len(esperado["serie"]), f"P{q_id:02d} divergência no tamanho da série"
            for item_obt, item_esp in zip(serie_obtida, esperado["serie"]):
                for k in item_esp:
                    assert str(item_obt[k]) == str(item_esp[k]), f"P{q_id:02d} divergência no campo {k}"
        elif "ano_epi" in esperado:
            serie_obtida = res.get("serie", [])
            assert serie_obtida[0]["ano_epi"] == esperado["ano_epi"]
            assert serie_obtida[0]["valor"] == esperado["valor"]
        elif "mes" in esperado:
            serie_obtida = res.get("serie", [])
            assert str(serie_obtida[0]["mes"]) == str(esperado["mes"])
            assert serie_obtida[0]["valor"] == esperado["valor"]
        elif "valor_principal" in esperado:
            assert res.get("valor") == esperado["valor_principal"], f"P{q_id:02d} divergência na taxa principal"
        elif "valor" in esperado:
            assert res.get("valor") == esperado["valor"], f"P{q_id:02d} divergência no valor escalar"
