import datetime as dt
from pathlib import Path
import pytest

from epidemai.config import settings
from epidemai.query_spec import (
    Cobertura,
    Condicao,
    Dimensao,
    IdadeExpressao,
    Medida,
    Ordenacao,
    QuerySpec,
    Tempo,
)
from epidemai.executor_generico import executar_query_spec_local
from epidemai.intencao import definicao_de_medida, medida_de, motivo_denominador_zero
from epidemai.vocabulario import CATALOGO_VERSAO, MetricaID

DB = settings.srag_db


def test_executar_total_casos():
    spec = QuerySpec(medida=Medida(tipo="contagem"))
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 2445
    assert res["selo"] in ("DADO", "DADO_PARCIAL")
    assert res["metadados"]["snapshot_registros"] == 2445
    assert "cobertura" in res
    assert res["cobertura"]["n_denominador"] == 2445
    assert res["cobertura"]["percentual_completude"] == 100.0


def test_executar_menores_2_anos_retorna_314():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="menor", valor=2, unidade="anos"),
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 314
    assert res["numerador"]["valor"] == 314


def test_executar_maiores_60_anos_retorna_906():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="maior_igual", valor=60, unidade="anos"),
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 906
    assert res["numerador"]["valor"] == 906


def test_executar_area_rural_retorna_133():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="BAIRRO_REF", operador="=", valor="AREA RURAL DE MOSSORO")],
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 133


def test_executar_serie_dimensao_ano_epi():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        dimensoes=[Dimensao(campo="ano_epi")],
    )
    res = executar_query_spec_local(spec, DB)
    assert res["serie"] is not None
    assert len(res["serie"]) > 0
    primeiro = res["serie"][0]
    assert "ano_epi" in primeiro
    assert "valor" in primeiro
    assert "numerador" in primeiro
    assert "denominador" in primeiro
    total_serie = sum(item["valor"] for item in res["serie"])
    assert total_serie == 2445


def test_executar_k_anonimato_serie_com_supressao():
    # Consulta bairros em 2024 (onde há bairros com < 5 casos)
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        dimensoes=[Dimensao(campo="bairro")],
        filtros=[Condicao(campo="ano_epi", operador="=", valor=2024)],
    )
    res = executar_query_spec_local(spec, DB, suprimir_territorial=True)
    serie = res["serie"]
    assert len(serie) > 0
    for item in serie:
        assert item["valor"] >= 5
    assert any(a["codigo"] == "supressao_territorial" for a in res["avisos"])


def test_executar_k_anonimato_serie_sem_supressao():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        dimensoes=[Dimensao(campo="bairro")],
        filtros=[Condicao(campo="ano_epi", operador="=", valor=2024)],
    )
    res = executar_query_spec_local(spec, DB, suprimir_territorial=False)
    serie = res["serie"]
    assert len(serie) > 0
    # Com suprimir_territorial=False, células com < 5 devem aparecer e aviso celula_pequena ser emitido
    valores_menores_5 = [item["valor"] for item in serie if 0 < item["valor"] < 5]
    assert len(valores_menores_5) > 0
    assert any(a["codigo"] == "celula_pequena" for a in res["avisos"])


def test_executar_k_anonimato_escalar():
    # Homem 18 anos em ALTO DO SUMARE (1 caso)
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[
            Condicao(campo="BAIRRO_REF", operador="=", valor="ALTO DO SUMARE"),
            Condicao(campo="CS_SEXO", operador="=", valor="M"),
            Condicao(campo="NU_IDADE_N", operador="=", valor=18),
        ],
    )
    # Sem supressão territorial
    res_sem = executar_query_spec_local(spec, DB, suprimir_territorial=False)
    assert res_sem["valor"] == 1
    assert any(a["codigo"] == "celula_pequena" for a in res_sem["avisos"])

    # Com supressão territorial
    res_com = executar_query_spec_local(spec, DB, suprimir_territorial=True)
    assert res_com["valor"] is None
    assert res_com["selo"] == "SEM_RESPOSTA"
    assert res_com["motivo"] == "supressao_territorial"
    assert any(a["codigo"] == "supressao_territorial" for a in res_com["avisos"])


def test_executar_aviso_periodo_incompleto_anos_borda():
    # Consulta com ano 2020
    spec_2020 = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="ano_epi", operador="=", valor=2020)],
    )
    res_2020 = executar_query_spec_local(spec_2020, DB)
    assert any(a["codigo"] == "periodo_incompleto" for a in res_2020["avisos"])

    # Consulta com ano 2026
    spec_2026 = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="ano_epi", operador="em", valor=[2025, 2026])],
    )
    res_2026 = executar_query_spec_local(spec_2026, DB)
    assert any(a["codigo"] == "periodo_incompleto" for a in res_2026["avisos"])


def test_executar_razao_letalidade():
    spec = QuerySpec(
        medida=Medida(
            tipo="razao",
            numerador=Condicao(campo="EVOLUCAO", operador="=", valor=2),
            denominador=Condicao(campo="EVOLUCAO", operador="em", valor=[1, 2]),
            unidade="%",
        ),
    )
    res = executar_query_spec_local(spec, DB)
    assert abs(res["valor"] - 29.15) < 0.05
    assert res["numerador"]["valor"] == 688
    assert res["denominador"]["valor"] == 2360
    assert res["cobertura"]["n_denominador"] == 2360
    assert abs(res["cobertura"]["percentual_completude"] - 96.52) < 0.1


def test_executar_zero_casos():
    # Condição impossível: idade 150 anos
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="NU_IDADE_N", operador="=", valor=150)],
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 0
    assert res["motivo"] == "zero_casos"


def test_executar_ordenacao_e_limite():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        dimensoes=[Dimensao(campo="ano_epi")],
        ordenacao=Ordenacao(campo="valor", direcao="desc"),
        limite=2,
    )
    res = executar_query_spec_local(spec, DB)
    serie = res["serie"]
    assert len(serie) == 2
    assert serie[0]["valor"] >= serie[1]["valor"]


def test_executar_com_dict_em_vez_de_queryspec():
    spec_dict = {
        "contrato_versao": "1.0.0",
        "medida": {"tipo": "contagem"},
    }
    res = executar_query_spec_local(spec_dict, DB)
    assert res["valor"] == 2445


def test_executar_estatisticas_resumo_media_min_max():
    # Média de idade
    spec_media = QuerySpec(
        medida=Medida(tipo="media", campo="NU_IDADE_N"),
    )
    res_media = executar_query_spec_local(spec_media, DB)
    assert res_media["valor"] is not None
    assert 35.0 <= res_media["valor"] <= 55.0

    # Mínimo e Máximo
    spec_min = QuerySpec(medida=Medida(tipo="minimo", campo="NU_IDADE_N"))
    res_min = executar_query_spec_local(spec_min, DB)
    assert res_min["valor"] == 0

    spec_max = QuerySpec(medida=Medida(tipo="maximo", campo="NU_IDADE_N"))
    res_max = executar_query_spec_local(spec_max, DB)
    assert res_max["valor"] >= 90


def test_executar_razao_denominador_zero():
    # Procura óbitos entre casos com sexo inexistente 'X' -> denominador 0
    spec = QuerySpec(
        medida=Medida(
            tipo="razao",
            numerador=Condicao(campo="EVOLUCAO", operador="=", valor=2),
            denominador=Condicao(campo="CS_SEXO", operador="=", valor="X"),
            unidade="%",
        ),
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] is None
    assert res["selo"] == "SEM_RESPOSTA"
    assert res["motivo"] == "denominador_zero"
    assert any(a["codigo"] == "denominador_zero" for a in res["avisos"])


def test_executar_supressao_total_serie():
    # Consulta apenas bairros com < 5 casos em 2025, de modo que todas as células são suprimidas
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        dimensoes=[Dimensao(campo="bairro")],
        filtros=[
            Condicao(campo="ano_epi", operador="=", valor=2025),
            Condicao(campo="bairro", operador="em", valor=["ABOLICOES", "ALTO DA BELA VISTA"]),
        ],
    )
    res = executar_query_spec_local(spec, DB, suprimir_territorial=True)
    assert res["selo"] == "SEM_RESPOSTA"
    assert res["motivo"] == "supressao_territorial"
    assert res["serie"] == []



def test_executar_cobertura_campo_valido():
    spec = QuerySpec(
        medida=Medida(
            tipo="contagem_condicional",
            condicao=Condicao(campo="EVOLUCAO", operador="=", valor=2),
        ),
        cobertura=Cobertura(denominador="registros_com_campo_valido"),
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 688
    # Campo EVOLUCAO possui 23 nulos e 38 ignorados (9) excluídos de 2445 registros totais (sobrando 2384 válidos: 1, 2, 3)
    assert res["cobertura"]["denominador"] == "registros_com_campo_valido"
    assert res["cobertura"]["n_denominador"] == 2384
    assert abs(res["cobertura"]["percentual_completude"] - 97.51) < 0.1


def test_executar_tempo_ultimos_ancorado_no_snapshot():
    # Consulta os últimos 180 dias relativos à âncora do snapshot
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        tempo=Tempo(ultimos=180, unidade_relativa="dias"),
    )
    res = executar_query_spec_local(spec, DB)
    # Com âncora no snapshot_epi_ate, encontra casos recentes do período
    assert res["valor"] is not None
    assert res["valor"] > 0
    assert res["selo"] in ("DADO", "DADO_PARCIAL")


def test_executar_sub_localidades_rurais_canonicalizadas():
    for label in ("ZONA RURAL", "AREA RURAL", "SITIO MAISA"):
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[Condicao(campo="BAIRRO_REF", operador="=", valor=label)],
        )
        res = executar_query_spec_local(spec, DB)
        # O banco contém exatamente 133 casos na área rural consolidada
        assert res["valor"] == 133, f"Esperado 133 casos para '{label}', obteve {res['valor']}"
        assert res["selo"] in ("DADO", "DADO_PARCIAL")


def test_executar_idade_entre_meses():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="entre", valor=0, valor_ate=12, unidade="meses"),
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] is not None
    assert res["valor"] > 0
    assert res["selo"] in ("DADO", "DADO_PARCIAL")


def test_executar_agregacoes_estatisticas_idade_normalizada():
    spec_media = QuerySpec(medida=Medida(tipo="media", campo="NU_IDADE_N"))
    res_media = executar_query_spec_local(spec_media, DB)
    assert res_media["valor"] is not None
    # Idade média esperada em anos no SIVEP Mossoró está entre 40 e 60 anos
    assert 40.0 <= res_media["valor"] <= 60.0
    assert res_media["selo"] in ("DADO", "DADO_PARCIAL")

    spec_min = QuerySpec(medida=Medida(tipo="minimo", campo="NU_IDADE_N"))
    res_min = executar_query_spec_local(spec_min, DB)
    assert res_min["valor"] is not None
    assert res_min["valor"] >= 0


def test_executar_ano_fora_do_snapshot_sem_resposta():
    # Teste com ano 2019 (< 2020)
    spec_2019 = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="ano_epi", operador="=", valor=2019)],
    )
    res_2019 = executar_query_spec_local(spec_2019, DB)
    assert res_2019["valor"] is None
    assert res_2019["selo"] == "SEM_RESPOSTA"
    assert res_2019["motivo"] == "ano_fora_do_snapshot"

    # Teste com ano 2027 (> 2026)
    spec_2027 = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="ano_epi", operador="=", valor=2027)],
    )
    res_2027 = executar_query_spec_local(spec_2027, DB)
    assert res_2027["valor"] is None
    assert res_2027["selo"] == "SEM_RESPOSTA"
    assert res_2027["motivo"] == "ano_fora_do_snapshot"

    # Teste com intervalo de datas via Tempo fora do snapshot
    spec_tempo = QuerySpec(
        medida=Medida(tipo="contagem"),
        tempo=Tempo(de=dt.date(2018, 1, 1), ate=dt.date(2018, 12, 31)),
    )
    res_tempo = executar_query_spec_local(spec_tempo, DB)
    assert res_tempo["valor"] is None
    assert res_tempo["selo"] == "SEM_RESPOSTA"
    assert res_tempo["motivo"] == "ano_fora_do_snapshot"


def test_envelope_de_casos_confirmados_usa_rotulo_do_catalogo():
    spec = QuerySpec(medida=medida_de(MetricaID.CASOS_CONFIRMADOS))
    d = definicao_de_medida(spec)
    assert d.id == "casos_confirmados"
    assert d.rotulo == "Casos confirmados"


def test_motivo_de_letalidade_encerrados():
    spec = QuerySpec(medida=medida_de(MetricaID.LETALIDADE_ENCERRADOS))
    assert motivo_denominador_zero(spec) == "sem_casos_encerrados"


def test_executar_query_spec_envelope_canonico_e_catalogo_versao():
    spec = QuerySpec(medida=medida_de(MetricaID.CASOS_CONFIRMADOS))
    res = executar_query_spec_local(spec, DB)
    assert res["metrica"]["id"] == "casos_confirmados"
    assert res["metrica"]["rotulo"] == "Casos confirmados"
    assert res["metadados"]["catalogo_versao"] == CATALOGO_VERSAO


def test_executar_query_spec_denominador_zero_taxonomizado():
    spec = QuerySpec(
        medida=medida_de(MetricaID.LETALIDADE_ENCERRADOS),
        filtros=[
            Condicao(campo="classi_fin", operador="em", valor=[4]),
            Condicao(campo="ano_epi", operador="=", valor=2026),
        ],
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] is None
    assert res["selo"] == "SEM_RESPOSTA"
    assert res["motivo"] == "sem_casos_encerrados"
    assert any(a["codigo"] == "denominador_zero" for a in res["avisos"])




