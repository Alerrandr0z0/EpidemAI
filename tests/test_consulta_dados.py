"""
TESTES DE CARACTERIZAÇÃO DO COMPILADOR E CONTRATO ANALÍTICO (FATIA 2 / QUERY SPEC v1.0.0)
========================================================================================
Garante que:
1. As 30 perguntas-ouro de SRAG Mossoró retornam valores com paridade exata
   contra a base real e os padrões epidemiológicos do SRAGBack via QuerySpec.
2. As constantes essenciais de referências SIVEP e catálogo de métricas estão preservadas.
3. A definição de ferramentas OpenAI Tool Calling está alinhada ao schema de QuerySpec.
4. Resolução de agentes etiológicos e formatação de cartões analíticos operam corretamente.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import pytest

from epidemai.config import settings
from epidemai.executor_generico import executar_query_spec_local
from epidemai.query_spec import QuerySpec
from epidemai.vocabulario import (
    CATALOGO_METRICAS,
    CONFIRMED_CLASSI_FIN,
    DEATH_OUTCOMES,
    OFFICIAL_BAIRROS,
    VENTILACAO_CODES,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = settings.srag_db
GOLD_DATA_PATH = BASE_DIR / "data" / "perguntas_ouro_dados.json"
GOLD = json.loads(GOLD_DATA_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# P0-6: Paridade de constantes com SRAGBack
# ---------------------------------------------------------------------------
def test_paridade_constantes_sragback():
    """Valida se as constantes replicadas batem com a verdade de references.py."""
    assert DEATH_OUTCOMES == {2}
    assert CONFIRMED_CLASSI_FIN == {1, 5}
    assert VENTILACAO_CODES == {1, 2}
    assert len(OFFICIAL_BAIRROS) == 30
    assert "SANTO ANTONIO" in OFFICIAL_BAIRROS
    assert "ABOLICOES" in OFFICIAL_BAIRROS


def test_catalogo_metricas_contem_definicoes_essenciais():
    """Verifica se todas as 9 métricas do catálogo têm fontes e fórmulas mapeadas."""
    metricas_obrigatorias = [
        "casos_notificados",
        "casos_confirmados",
        "obitos_totais",
        "internacoes_uti",
        "hospitalizacoes_totais",
        "suporte_ventilatorio",
        "letalidade_encerrados",
        "letalidade_notificados",
        "taxa_uti_hospitalizados",
    ]
    for m in metricas_obrigatorias:
        assert m in CATALOGO_METRICAS
        metrica_def = CATALOGO_METRICAS[m]
        assert metrica_def.rotulo
        assert metrica_def.fonte_definicao
        assert metrica_def.rotulo_numerador


def test_tool_definition_srag_schema_valido():
    from epidemai.tool_definition import obter_tool_definition_srag

    tool = obter_tool_definition_srag()
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "consultar_dados_srag"
    params = tool["function"]["parameters"]
    assert "medida" in params["properties"]
    assert "filtros" in params["properties"]


# ---------------------------------------------------------------------------
# As 30 Perguntas-Ouro Gabaritadas via QuerySpec
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_gold_30_perguntas_via_queryspec():
    """Valida as 30 perguntas-ouro contra o snapshot SQLite local com 100% de acurácia via QuerySpec."""
    assert len(GOLD) == 30, "O conjunto de perguntas-ouro deve ter exatamente 30 perguntas."

    for item in GOLD:
        q_id = item["id"]
        spec = QuerySpec.model_validate(item["spec_esperada"])
        res = executar_query_spec_local(spec, DB_PATH, hoje=dt.date(2026, 1, 10))
        esperado = item["resultado_esperado"]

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
        else:
            pytest.fail(f"P{q_id:02d} formato de asserção não reconhecido")


def test_resolver_principal_agente_etiologico():
    from epidemai.analitico import resolver_consulta_analitica
    from epidemai.vocabulario import DimensaoID, MetricaID, Ordenacao

    consulta, sobras, erro = resolver_consulta_analitica("Qual foi o principal agente etiológico?")

    assert sobras == []
    assert erro is None
    assert consulta is not None
    assert consulta.metrica == MetricaID.CASOS_NOTIFICADOS
    assert consulta.dimensoes == [DimensaoID.CLASSI_FIN]
    assert consulta.ordenacao == Ordenacao(campo="valor", direcao="desc")
    assert consulta.limite == 1


def test_resolver_distribuicao_agentes_etiologicos_sem_limite():
    from epidemai.analitico import resolver_consulta_analitica
    from epidemai.vocabulario import DimensaoID

    consulta, _, _ = resolver_consulta_analitica("Quais os agentes etiológicos?")
    assert consulta is not None
    assert consulta.dimensoes == [DimensaoID.CLASSI_FIN]
    assert consulta.limite is None


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_cartao_serie_etiologia_rotula_agentes():
    from epidemai.analitico import formatar_cartao_analitico
    from epidemai.query_spec import Condicao, Dimensao, Medida, Ordenacao, QuerySpec

    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        dimensoes=[Dimensao(campo="classi_fin")],
        filtros=[
            Condicao(campo="bairro", operador="em", valor=["NOVA BETANIA"]),
            Condicao(campo="sexo", operador="=", valor="F"),
        ],
        ordenacao=Ordenacao(campo="valor", direcao="desc"),
    )
    resultado = executar_query_spec_local(spec, DB_PATH, suprimir_territorial=False)
    cartao = formatar_cartao_analitico(resultado)

    assert "COVID-19" in cartao
    assert "Não Especificada" in cartao
    assert "| **5** |" not in cartao


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_classi_fin_agrega_nulos_como_nao_especificada():
    from epidemai.query_spec import Condicao, Dimensao, Medida, QuerySpec

    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        dimensoes=[Dimensao(campo="classi_fin")],
        filtros=[
            Condicao(campo="bairro", operador="em", valor=["NOVA BETANIA"]),
            Condicao(campo="sexo", operador="=", valor="F"),
        ],
    )
    resultado = executar_query_spec_local(spec, DB_PATH, suprimir_territorial=False)
    itens = [i for i in resultado["serie"] if i["classi_fin"] == 4]

    assert len(itens) == 1
    assert itens[0]["valor"] == 14
