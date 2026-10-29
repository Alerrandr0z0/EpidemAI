"""
TESTES DE REGRESSÃO DE CASOS P0: IDADE, TEMPO E TERRITÓRIO
==========================================================
Verificação de ponta a ponta dos casos P0 corrigidos pela arquitetura QuerySpec:
1. Menores de 2 anos (não dá zero, retorna exatamente 314 casos)
2. Maiores de 60 anos (não dá 28, retorna exatamente 906 casos)
3. Criança de 18 meses (aproxima para 1 ano com 62 casos e aviso aproximacao_granularidade_idade)
4. Área rural (consolida 133 casos sob BAIRRO_REF='AREA RURAL DE MOSSORO')
5. Anos fora do snapshot (anos como 2019 e 2027 falham fechado com aviso ano_fora_do_snapshot / ValueError, nunca retornando o total 2445)
6. Anos de borda 2020 e 2026 (2020 retorna 14 casos com periodo_incompleto; 2026 retorna 0 casos com periodo_incompleto)
"""
import datetime as dt
import pytest

from epidemai.config import settings
from epidemai.executor_generico import executar_query_spec_local
from epidemai.query_spec import Condicao, IdadeExpressao, Medida, QuerySpec, Tempo

DB = settings.srag_db


def test_p0_menores_2_anos_nao_da_zero():
    """Garante que menores de 2 anos não retorne 0 por conflito de faixas/unidades, e sim 314 casos."""
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="menor", valor=2, unidade="anos"),
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 314, f"Esperado 314 casos, obteve {res['valor']}"
    assert res["numerador"]["valor"] == 314


def test_p0_maiores_60_anos_nao_da_28():
    """Garante que maiores de 60 anos não retorne 28 (distorção legado), e sim 906 casos."""
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="maior_igual", valor=60, unidade="anos"),
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 906, f"Esperado 906 casos, obteve {res['valor']}"
    assert res["numerador"]["valor"] == 906


def test_p0_crianca_18_meses_aproxima_para_1_ano_com_nota():
    """Garante que 18 meses mapeie para 1 ano completo (62 casos) emitindo aviso aproximacao_granularidade_idade."""
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="exato", valor=18, unidade="meses"),
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 62, f"18 meses deve mapear para 1 ano completo (62 casos), obteve {res['valor']}"
    avisos_codigos = [a["codigo"] for a in res.get("avisos", [])]
    assert (
        "aproximacao_granularidade_idade" in avisos_codigos
    ), f"Aviso 'aproximacao_granularidade_idade' ausente nos avisos: {avisos_codigos}"


def test_p0_area_rural_consolida_133_casos():
    """Garante agregação e consolidação correta do agregado rural (133 casos)."""
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="BAIRRO_REF", operador="=", valor="AREA RURAL DE MOSSORO")],
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 133, f"Esperado 133 registros rurais agregados, obteve {res['valor']}"


def test_p0_anos_fora_do_snapshot_recusa_fail_closed():
    """Garante fail-closed para anos fora do snapshot [2020..2026] (ex: 2019, 2027), nunca retornando o total da base (2445)."""
    for ano in (2019, 2027):
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[Condicao(campo="ano_epi", operador="=", valor=ano)],
        )
        try:
            res = executar_query_spec_local(spec, DB)
            avisos_codigos = [a["codigo"] for a in res.get("avisos", [])]
            assert (
                "ano_fora_do_snapshot" in avisos_codigos
            ), f"Esperado aviso 'ano_fora_do_snapshot' para ano {ano}, avisos: {avisos_codigos}"
            assert res.get("valor") != 2445, f"Ano fora do snapshot {ano} retornou total geral (2445)"
            assert res.get("valor") in (0, None), f"Esperado 0 ou None para ano fora {ano}, obteve {res.get('valor')}"
        except ValueError:
            pass  # Fail-closed via exceção explícita também é válido

    # Também testar com cláusula temporal Tempo
    spec_tempo_fora = QuerySpec(
        medida=Medida(tipo="contagem"),
        tempo=Tempo(de=dt.date(2019, 1, 1), ate=dt.date(2019, 12, 31)),
    )
    try:
        res_tempo = executar_query_spec_local(spec_tempo_fora, DB)
        avisos_codigos = [a["codigo"] for a in res_tempo.get("avisos", [])]
        assert "ano_fora_do_snapshot" in avisos_codigos
        assert res_tempo.get("valor") != 2445
        assert res_tempo.get("valor") in (0, None)
    except ValueError:
        pass


def test_p0_anos_borda_2020_e_2026_emitem_periodo_incompleto():
    """Garante tratamento correto de anos parciais de borda (2020 com 14 casos, 2026 com 0 casos, ambos com periodo_incompleto)."""
    # 2020 retorna 14 casos com aviso periodo_incompleto
    spec_2020 = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="ano_epi", operador="=", valor=2020)],
    )
    res_2020 = executar_query_spec_local(spec_2020, DB)
    assert res_2020["valor"] == 14, f"Esperado 14 casos em 2020, obteve {res_2020['valor']}"
    avisos_2020 = [a["codigo"] for a in res_2020.get("avisos", [])]
    assert "periodo_incompleto" in avisos_2020, "Esperado aviso 'periodo_incompleto' para 2020"

    # 2026 retorna 0 casos com aviso periodo_incompleto
    spec_2026 = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="ano_epi", operador="=", valor=2026)],
    )
    res_2026 = executar_query_spec_local(spec_2026, DB)
    assert res_2026["valor"] == 0, f"Esperado 0 casos em 2026, obteve {res_2026['valor']}"
    avisos_2026 = [a["codigo"] for a in res_2026.get("avisos", [])]
    assert "periodo_incompleto" in avisos_2026, "Esperado aviso 'periodo_incompleto' para 2026"
