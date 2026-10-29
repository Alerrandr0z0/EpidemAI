from epidemai.sql_fragmentos import (
    ANO_EPI_SQL,
    BAIRRO_SQL,
    SEMANA_EPI_SQL,
    ZONA_SQL,
    sql_lista,
)


def test_fragmentos_contem_expressoes_canonicas():
    assert "strftime('%Y'" in ANO_EPI_SQL
    assert "DT_SIN_PRI" in ANO_EPI_SQL
    assert "julianday" in SEMANA_EPI_SQL
    assert "AREA RURAL DE MOSSORO" in BAIRRO_SQL
    assert "ZONA" in ZONA_SQL


def test_sql_lista_formata_strings():
    assert sql_lista(["A", "B"]) == "'A', 'B'"
