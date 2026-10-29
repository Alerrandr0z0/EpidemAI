"""Fragmentos SQL determinísticos para CTEs e colunas calculadas de SRAG."""

from __future__ import annotations

from typing import Any


def sql_lista(valores: Any) -> str:
    """Literal SQL apenas para constantes internas (nunca entrada do usuário)."""
    return ", ".join(f"'{v}'" for v in valores)


from epidemai.vocabulario import (
    BAIRRO_LABELS,
    MISSING_BAIRRO_LABEL,
    RURAL_AGGREGATE_LABEL,
)

BAIRRO_SQL = (
    "CASE "
    "WHEN TRIM(UPPER(COALESCE(BAIRRO_REF, ''))) = '' THEN 'NAO INFORMADO' "
    "WHEN TRIM(UPPER(BAIRRO_REF)) = 'ZONA RURAL' THEN 'AREA RURAL DE MOSSORO' "
    f"WHEN TRIM(UPPER(BAIRRO_REF)) IN ({sql_lista(sorted(BAIRRO_LABELS))}) "
    "THEN TRIM(UPPER(BAIRRO_REF)) "
    "ELSE 'AREA RURAL DE MOSSORO' "
    "END"
)

ZONA_SQL = (
    "CASE "
    "WHEN UPPER(TRIM(COALESCE(ZONA, ''))) = 'RURAL' "
    f"AND TRIM(UPPER(COALESCE(BAIRRO_REF, ''))) IN ({sql_lista(sorted(BAIRRO_LABELS))}) "
    "AND TRIM(UPPER(COALESCE(BAIRRO_REF, ''))) "
    f"NOT IN ('{RURAL_AGGREGATE_LABEL}', '{MISSING_BAIRRO_LABEL}') "
    "THEN 'Urbana' "
    "WHEN ZONA IS NULL OR TRIM(ZONA) = '' THEN 'Nao informado' "
    "ELSE ZONA "
    "END"
)

# Semana epidemiológica: domingo a sábado; o ano é o da quarta-feira.
# Equivale a srag.data.analytics.filters.epi_week_year.
ANO_EPI_SQL = (
    "CAST(strftime('%Y', date("
    "DT_SIN_PRI, '-' || strftime('%w', DT_SIN_PRI) || ' days', '+3 days'"
    ")) AS INTEGER)"
)

SEMANA_EPI_SQL = (
    "CAST(("
    "julianday(date(DT_SIN_PRI, '-' || strftime('%w', DT_SIN_PRI) || ' days')) "
    "- julianday(date("
    "printf('%04d-01-04', _ano_epi), "
    "'-' || strftime('%w', printf('%04d-01-04', _ano_epi)) || ' days'"
    "))"
    ") / 7 AS INTEGER) + 1"
)

__all__ = [
    "ANO_EPI_SQL",
    "SEMANA_EPI_SQL",
    "BAIRRO_SQL",
    "ZONA_SQL",
    "sql_lista",
]
