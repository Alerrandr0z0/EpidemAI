"""
TESTES DE CARACTERIZAÇÃO DO COMPILADOR E CONTRATO ANALÍTICO (FATIA 2)
====================================================================
Garante que:
1. O LLM não gera SQL — o compilador gera SQL seguro e parametrizado a partir
   do contrato Pydantic `Consulta` (extra="forbid").
2. As 30 perguntas-ouro de SRAG Mossoró retornam valores com paridade exata
   contra a base real e os padrões epidemiológicos do SRAGBack.
3. A semântica temporal oficial é epidemiológica: `ano_epi` e `semana_epi`
   derivados de DT_SIN_PRI com convenção de quarta-feira.
4. A normalização territorial e a regra de privacidade k=5 em bairros são
   aplicadas deterministicamente (zona 2.369 urbana / 70 rural / 6 não informado).
5. A regra de letalidade oficial espelha rigorosamente o SRAGBack
   (óbitos / encerrados), reportando denominador zero como null com motivo explícito.
6. Injeções de SQL, campos desconhecidos, direções inválidas e filtros conflitantes
   falham fechados (ValidationError).
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import pytest
from pydantic import ValidationError

from epidemai.consulta import (
    CATALOGO_METRICAS,
    CONFIRMED_CLASSI_FIN,
    DEATH_OUTCOMES,
    OFFICIAL_BAIRROS,
    VENTILACAO_CODES,
    Consulta,
    DimensaoID,
    Escopo,
    Filtros,
    MetricaID,
    compilar_consulta_sql,
    executar_consulta_local,
    obter_proveniencia,
)

from epidemai.config import settings

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = settings.srag_db
GOLD_DATA_PATH = BASE_DIR / "data" / "perguntas_ouro_dados.json"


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


# ---------------------------------------------------------------------------
# P0-4: Contrato fail-closed e segurança contra injeção
# ---------------------------------------------------------------------------
def test_contrato_fail_closed_campos_desconhecidos():
    """Garante que campos desconhecidos (typos) são rejeitados por extra='forbid'."""
    with pytest.raises(ValidationError):
        Consulta.from_dict({
            "metrica": "casos_notificados",
            "campo_inexistente": "valor",
        })

    with pytest.raises(ValidationError):
        Consulta.from_dict({
            "metrica": "casos_notificados",
            "filtros": {"campo_inventado": 123},
        })


def test_rejeicao_metrica_e_dimensao_desconhecidas():
    """Valida que métricas ou dimensões fora do enum levantam ValidationError."""
    with pytest.raises(ValidationError):
        Consulta.from_dict({"metrica": "metrica_inventada"})

    with pytest.raises(ValidationError):
        Consulta.from_dict({
            "metrica": "casos_notificados",
            "dimensoes": ["dimensao_inventada"],
        })


def test_rejeicao_direcao_ordenacao_maliciosa():
    """Garante que direcao fora de asc/desc falha fechado, impedindo injeção."""
    with pytest.raises(ValidationError):
        Consulta.from_dict({
            "metrica": "casos_notificados",
            "dimensoes": ["ano_epi"],
            "ordenacao": {"campo": "valor", "direcao": "desc; DROP TABLE casos_srag; --"},
        })


def test_rejeicao_bairro_nao_canonico_ou_sqli():
    """Garante que nomes de bairros sofrem validação estrita antes de chegar ao SQL."""
    with pytest.raises(ValidationError):
        Consulta.from_dict({
            "metrica": "casos_notificados",
            "filtros": {"bairros": ["SANTO ANTONIO'; DROP TABLE casos_srag; --"]},
        })


def test_rejeicao_conflito_confirmados_com_classi_fin():
    """casos_confirmados com classi_fin divergente de {1, 5} deve falhar."""
    with pytest.raises(ValidationError):
        Consulta.from_dict({
            "metrica": "casos_confirmados",
            "filtros": {"classi_fin": [2]},  # 2 é 'Outro vírus', não confirmado
        })


def test_rejeicao_anos_epi_e_periodo_simultaneos():
    """anos_epi e periodo preenchidos juntos geram ambiguidade e devem falhar."""
    with pytest.raises(ValidationError):
        Consulta.from_dict({
            "metrica": "casos_notificados",
            "filtros": {
                "anos_epi": [2021],
                "periodo": {"de": "2021-01-01", "ate": "2021-12-31"},
            },
        })


def test_compilador_sql_usa_parametros_blindados():
    """Garante que filtros de período e códigos são passados via parâmetros ?."""
    consulta = Consulta.from_dict({
        "metrica": "casos_notificados",
        "filtros": {
            "bairros": ["SANTO ANTONIO"],
            "periodo": {"de": "2021-01-01", "ate": "2021-12-31"},
        },
    })
    sql, params = compilar_consulta_sql(consulta)
    assert "?" in sql
    assert "2021-01-01" in params
    assert "2021-12-31" in params
    assert "SANTO ANTONIO" in params


# ---------------------------------------------------------------------------
# P0-1 & P0-5: Letalidade, denominador zero e proveniência
# ---------------------------------------------------------------------------
def test_letalidade_oficial_usa_casos_encerrados_no_denominador():
    """Verifica a regra de negócio da letalidade: EVOLUCAO=2 / EVOLUCAO IN (1, 2)."""
    consulta = Consulta.from_dict({"metrica": "letalidade_encerrados"})
    sql, _ = compilar_consulta_sql(consulta)
    assert "SUM(CASE WHEN EVOLUCAO = 2 THEN 1 ELSE 0 END) AS numerador" in sql
    assert "SUM(CASE WHEN EVOLUCAO IN (1, 2) THEN 1 ELSE 0 END) AS denominador" in sql


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_denominador_zero_retorna_null_com_motivo():
    """Garante que divisão por zero retorna valor null e motivo, nunca 0% falso."""
    consulta = Consulta.from_dict({
        "metrica": "letalidade_encerrados",
        "filtros": {"classi_fin": [4], "anos_epi": [2026]},  # 2026 tem 0 casos
    })
    res = executar_consulta_local(consulta, DB_PATH, hoje=dt.date(2026, 1, 10))
    assert res["valor"] is None
    assert res["selo"] == "SEM_RESPOSTA"
    assert res["motivo"] == "sem_casos_encerrados"
    assert any(a["codigo"] == "denominador_zero" for a in res["avisos"])


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_proveniencia_e_metadados_completos():
    """Verifica se o resultado carrega sha256, datas de corte e versao do catalogo."""
    consulta = Consulta.from_dict({"metrica": "casos_notificados"})
    res = executar_consulta_local(consulta, DB_PATH, hoje=dt.date(2026, 1, 10))
    meta = res["metadados"]
    assert meta["snapshot"] == "srag_mossoro.db"
    assert len(meta["snapshot_sha256"]) == 64
    assert meta["snapshot_ate"] == "2026-01-06"
    assert meta["snapshot_epi_ate"] == "2025-12-19"
    assert meta["catalogo_versao"] == "v0.1"
    assert meta["snapshot_registros"] == 2445


# ---------------------------------------------------------------------------
# P0-3: Normalização territorial e privacidade k=5
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_normalizacao_zonas_paridade_painel():
    """Verifica se a distribuição de zonas bate rigorosamente com o SRAGBack (2369 / 70 / 6)."""
    consulta = Consulta.from_dict({
        "metrica": "casos_notificados",
        "dimensoes": ["zona"],
        "ordenacao": {"campo": "valor", "direcao": "desc"},
    })
    res = executar_consulta_local(consulta, DB_PATH, hoje=dt.date(2026, 1, 10))
    serie = res["serie"]
    esperado = [
        {"zona": "Urbana", "valor": 2369},
        {"zona": "Rural", "valor": 70},
        {"zona": "Nao informado", "valor": 6},
    ]
    assert serie == esperado


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_supressao_k_anonimato_bairros():
    """Garante que células com < 5 casos são suprimidas na agregação por bairro."""
    consulta = Consulta.from_dict({
        "metrica": "casos_notificados",
        "dimensoes": ["bairro"],
        "filtros": {"anos_epi": [2024]},  # Em 2024 há bairros com < 5 casos
        "ordenacao": {"campo": "valor", "direcao": "asc"},
    })
    res = executar_consulta_local(consulta, DB_PATH, hoje=dt.date(2026, 1, 10))
    serie = res["serie"]
    assert len(serie) > 0
    # Nenhuma célula pode ter menos que 5 casos
    for item in serie:
        assert item["valor"] >= 5, f"Bairro {item['bairro']} exposto com < 5 casos ({item['valor']})"
    assert any(a["codigo"] == "supressao_territorial" for a in res["avisos"])


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_consulta_sem_supressao_chat_e_distincao_zero():
    # 1. Homem 22 anos Alto do Sumaré deve retornar valor=0 e motivo="zero_casos"
    c_zero = Consulta(
        metrica=MetricaID.CASOS_NOTIFICADOS,
        filtros=Filtros(bairros=["ALTO DO SUMARE"], sexo="M", idade_anos=22),
    )
    res_zero = executar_consulta_local(c_zero, DB_PATH, suprimir_territorial=False)
    assert res_zero["valor"] == 0
    assert res_zero.get("motivo") == "zero_casos"

    # 2. Homem 18 anos Alto do Sumaré (n=1) com suprimir_territorial=False deve retornar valor=1 com aviso celula_pequena
    c_pequeno = Consulta(
        metrica=MetricaID.CASOS_NOTIFICADOS,
        filtros=Filtros(bairros=["ALTO DO SUMARE"], sexo="M", idade_anos=18),
    )
    res_peq = executar_consulta_local(c_pequeno, DB_PATH, suprimir_territorial=False)
    assert res_peq["valor"] == 1
    assert any(a["codigo"] == "celula_pequena" for a in res_peq["avisos"])


def test_filtro_idade_anos_exata():
    c = Consulta.from_dict({
        "metrica": "casos_notificados",
        "filtros": {"idade_anos": 22}
    })
    sql, params = compilar_consulta_sql(c)
    assert "NU_IDADE_N" in sql
    assert 22 in params


def test_sql_trata_tp_idade_nulo_como_anos():
    """No padrão SIVEP, TP_IDADE IS NULL é contabilizado em anos."""
    c = Consulta.from_dict({
        "metrica": "casos_notificados",
        "filtros": {"idade_anos": 22}
    })
    sql, _ = compilar_consulta_sql(c)
    assert "TP_IDADE IS NULL" in sql


def test_validacao_idade_min_maior_que_max_falha_fechada():
    """Filtros de idade com min > max devem falhar fechado com ValidationError."""
    with pytest.raises(ValidationError):
        Consulta.from_dict({
            "metrica": "casos_notificados",
            "filtros": {"idade_min": 50, "idade_max": 20}
        })


def test_validacao_idade_anos_com_idade_min_falha_fechada():
    """Filtros que combinam idade exata com idade min/max devem falhar fechado."""
    with pytest.raises(ValidationError):
        Consulta.from_dict({
            "metrica": "casos_notificados",
            "filtros": {"idade_anos": 25, "idade_min": 20}
        })



def test_filtro_idade_intervalo():
    c = Consulta.from_dict({
        "metrica": "casos_notificados",
        "filtros": {"idade_min": 20, "idade_max": 30}
    })
    sql, params = compilar_consulta_sql(c)
    assert 20 in params
    assert 30 in params


def test_tool_definition_srag_schema_valido():
    from epidemai.consulta import obter_tool_definition_srag
    tool = obter_tool_definition_srag()
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "consultar_dados_srag"
    params = tool["function"]["parameters"]
    assert "metrica" in params["properties"]
    assert "filtros" in params["properties"]



# ---------------------------------------------------------------------------
# As 30 Perguntas-Ouro Gabaritadas
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_30_perguntas_ouro_gabarito():
    """Valida as 30 perguntas-ouro contra o snapshot SQLite local com 100% de acurácia."""
    with open(GOLD_DATA_PATH, "r", encoding="utf-8") as f:
        perguntas = json.load(f)

    assert len(perguntas) == 30, "O conjunto de perguntas-ouro deve ter exatamente 30 perguntas."

    for p in perguntas:
        q_id = p["id"]
        consulta_dict = p["consulta_esperada"]
        esperado = p["resultado_esperado"]

        consulta = Consulta.from_dict(consulta_dict)
        res = executar_consulta_local(consulta, DB_PATH, hoje=dt.date(2026, 1, 10))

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
    from epidemai.consulta import DimensaoID, MetricaID, Ordenacao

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
    from epidemai.consulta import DimensaoID

    consulta, _, _ = resolver_consulta_analitica("Quais os agentes etiológicos?")
    assert consulta is not None
    assert consulta.dimensoes == [DimensaoID.CLASSI_FIN]
    assert consulta.limite is None


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_cartao_serie_etiologia_rotula_agentes():
    from epidemai.analitico import formatar_cartao_analitico
    from epidemai.consulta import Consulta, DimensaoID, Filtros, MetricaID, Ordenacao, executar_consulta_local

    consulta = Consulta(
        metrica=MetricaID.CASOS_NOTIFICADOS,
        dimensoes=[DimensaoID.CLASSI_FIN],
        filtros=Filtros(bairros=["NOVA BETANIA"], sexo="F"),
        ordenacao=Ordenacao(campo="valor", direcao="desc"),
    )
    resultado = executar_consulta_local(consulta, DB_PATH, suprimir_territorial=False)
    cartao = formatar_cartao_analitico(resultado)

    assert "COVID-19" in cartao
    assert "Não Especificada" in cartao
    assert "| **5** |" not in cartao


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_classi_fin_agrega_nulos_como_nao_especificada():
    from epidemai.consulta import Consulta, DimensaoID, Filtros, MetricaID, executar_consulta_local

    consulta = Consulta(
        metrica=MetricaID.CASOS_NOTIFICADOS,
        dimensoes=[DimensaoID.CLASSI_FIN],
        filtros=Filtros(bairros=["NOVA BETANIA"], sexo="F"),
    )
    resultado = executar_consulta_local(consulta, DB_PATH, suprimir_territorial=False)
    itens = [i for i in resultado["serie"] if i["classi_fin"] == 4]

    assert len(itens) == 1
    assert itens[0]["valor"] == 14

