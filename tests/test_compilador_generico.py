import datetime as dt
import sqlite3
import pytest

from epidemai.config import settings
from epidemai.query_spec import (
    Cobertura,
    Condicao,
    Dimensao,
    IdadeExpressao,
    Medida,
    QuerySpec,
    Tempo,
)
from epidemai.compilador_generico import compilar_query_spec_sql
from epidemai.registro_campos import obter_registro_campos


def test_compilacao_contagem_simples():
    spec = QuerySpec(medida=Medida(tipo="contagem"))
    sql, params = compilar_query_spec_sql(spec)
    assert "COUNT(*) AS numerador" in sql
    assert "NULL AS denominador" in sql
    assert "COUNT(*) AS _n" in sql
    assert "WITH base AS (" in sql
    assert "FROM enr" in sql
    assert params == []


def test_compilacao_filtro_territorial_rural_agregado():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="BAIRRO_REF", operador="=", valor="AREA RURAL DE MOSSORO")],
    )
    sql, params = compilar_query_spec_sql(spec)
    assert "_bairro IN (" in sql or "_bairro = ?" in sql
    assert "AREA RURAL DE MOSSORO" in params


def test_compilacao_bairro_minusculo_normalizado():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="BAIRRO_REF", operador="=", valor="area rural de mossoro")],
    )
    sql, params = compilar_query_spec_sql(spec)
    assert "AREA RURAL DE MOSSORO" in params


def test_compilacao_entre_sem_valor_ate_falha():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="NU_IDADE_N", operador="entre", valor=10)],
    )
    with pytest.raises(ValueError, match="valor_ate"):
        compilar_query_spec_sql(spec)


def test_compilacao_idade_menor_que_2_anos():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="menor", valor=2, unidade="anos"),
    )
    sql, params = compilar_query_spec_sql(spec)
    # Garante que cobre anos, meses e dias sem conflitar com idade_anos == 2
    assert "TP_IDADE = 3 AND NU_IDADE_N < ?" in sql
    assert "TP_IDADE = 2 AND NU_IDADE_N < ?" in sql
    assert 2 in params
    assert 24 in params


def test_compilacao_idade_maior_igual_60():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="maior_igual", valor=60, unidade="anos"),
    )
    sql, params = compilar_query_spec_sql(spec)
    assert "TP_IDADE = 3 AND NU_IDADE_N >= ?" in sql
    assert 60 in params


def test_compilacao_idade_exato_anos():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="exato", valor=5, unidade="anos"),
    )
    sql, params = compilar_query_spec_sql(spec)
    assert "NU_IDADE_N" in sql
    assert 5 in params


def test_compilacao_idade_entre():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="entre", valor=20, valor_ate=40, unidade="anos"),
    )
    sql, params = compilar_query_spec_sql(spec)
    assert "BETWEEN ? AND ?" in sql
    assert 20 in params
    assert 40 in params


def test_compilacao_filtros_operadores_diversos():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[
            Condicao(campo="CS_SEXO", operador="=", valor="M"),
            Condicao(campo="CLASSI_FIN", operador="em", valor=["1", "5"]),
            Condicao(campo="NU_IDADE_N", operador="entre", valor=10, valor_ate=20),
        ],
    )
    sql, params = compilar_query_spec_sql(spec)
    assert "UPPER(TRIM(CS_SEXO)) = ?" in sql or "CS_SEXO = ?" in sql
    assert "COALESCE(CLASSI_FIN, 4) IN (?, ?)" in sql or "CLASSI_FIN IN (?, ?)" in sql
    assert "NU_IDADE_N BETWEEN ? AND ?" in sql
    assert "M" in params
    assert "1" in params
    assert "5" in params
    assert 10 in params
    assert 20 in params


def test_compilacao_medida_contagem_condicional_denominador_valido():
    spec = QuerySpec(
        medida=Medida(
            tipo="contagem_condicional",
            condicao=Condicao(campo="EVOLUCAO", operador="=", valor="2"),
        ),
        cobertura=Cobertura(denominador="registros_com_campo_valido"),
    )
    sql, params = compilar_query_spec_sql(spec)
    assert "SUM(CASE WHEN EVOLUCAO = ? THEN 1 ELSE 0 END) AS numerador" in sql
    assert "EVOLUCAO IS NOT NULL" in sql
    assert "AS denominador" in sql
    assert "2" in params
    assert "9" in params  # ignorados excluídos do denominador


def test_compilacao_medida_razao():
    spec = QuerySpec(
        medida=Medida(
            tipo="razao",
            numerador=Condicao(campo="EVOLUCAO", operador="=", valor="2"),
            denominador=Condicao(campo="EVOLUCAO", operador="em", valor=["1", "2"]),
        ),
    )
    sql, params = compilar_query_spec_sql(spec)
    assert "SUM(CASE WHEN EVOLUCAO = ? THEN 1 ELSE 0 END) AS numerador" in sql
    assert "SUM(CASE WHEN EVOLUCAO IN (?, ?) THEN 1 ELSE 0 END) AS denominador" in sql
    assert "2" in params
    assert "1" in params


def test_compilacao_dimensoes_e_group_by():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        dimensoes=[Dimensao(campo="ano_epi"), Dimensao(campo="bairro")],
    )
    sql, params = compilar_query_spec_sql(spec)
    assert "_ano_epi AS ano_epi" in sql
    assert "_bairro AS bairro" in sql
    assert "GROUP BY _ano_epi, _bairro" in sql


def test_compilacao_tempo_filtro_de_ate():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        tempo=Tempo(campo="DT_SIN_PRI", de=dt.date(2023, 1, 1), ate=dt.date(2023, 12, 31)),
    )
    sql, params = compilar_query_spec_sql(spec)
    assert "DT_SIN_PRI BETWEEN ? AND ?" in sql
    assert "2023-01-01" in params
    assert "2023-12-31" in params


def test_compilacao_campo_desconhecido_rejeita_fail_closed():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="CAMPO_INVENTADO", operador="=", valor="123")],
    )
    with pytest.raises(ValueError, match="não reconhecido"):
        compilar_query_spec_sql(spec)


def test_compilacao_execucao_sqlite_real():
    db_path = settings.srag_db
    if not db_path.exists():
        pytest.skip("Banco srag_mossoro.db ausente")

    spec = QuerySpec(
        medida=Medida(
            tipo="contagem_condicional",
            condicao=Condicao(campo="EVOLUCAO", operador="=", valor="2"),
        ),
        dimensoes=[Dimensao(campo="ano_epi")],
        filtros=[Condicao(campo="BAIRRO_REF", operador="=", valor="AREA RURAL DE MOSSORO")],
        idade=IdadeExpressao(operador="maior_igual", valor=60, unidade="anos"),
    )
    sql, params = compilar_query_spec_sql(spec)

    uri = f"file:{db_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.execute("PRAGMA query_only = ON")
        cursor = conn.execute(sql, params)
        rows = cursor.fetchall()
        assert len(rows) >= 0  # Query executou perfeitamente sem erro de sintaxe SQL
        # Se houver resultados, cada linha tem (ano_epi, numerador, denominador, _n)
        for row in rows:
            assert len(row) == 4
