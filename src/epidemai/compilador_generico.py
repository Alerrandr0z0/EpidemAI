"""
COMPILADOR SQL GENÉRICO PARA QUERYSPEC (CAMADA DE CONSULTA ABERTA)
===================================================================
Compila instâncias tipadas de ``QuerySpec`` em consultas SQL SQLite
estritamente parametrizadas sobre a tabela ``casos_srag`` enriquecida.

Invariantes implementados:
- I1/I2: Compilador determinístico; o LLM nunca escreve SQL nem seleciona
  denominadores diretamente.
- I3: Falha fechada (fail-closed); campos ou operadores não suportados pelo
  registro de campos levantam ValueError imediato.
- I5: Tempo canônico epidemiológico baseado em semanas epidemiológicas e
  data de primeiros sintomas (ou campo temporal configurado).
- I6: Normalização territorial e preservação do agregado rural.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

from epidemai.query_spec import (
    Cobertura,
    Condicao,
    Dimensao,
    IdadeExpressao,
    Medida,
    QuerySpec,
    Tempo,
)
from epidemai.registro_campos import RegistroCampos, obter_registro_campos
from epidemai.sql_fragmentos import (
    ANO_EPI_SQL,
    BAIRRO_SQL,
    SEMANA_EPI_SQL,
    ZONA_SQL,
)
from epidemai.vocabulario import canonical_bairro

_COLUNAS_VIRTUAIS = {
    "_ano_epi",
    "ano_epi",
    "_semana_epi",
    "semana_epi",
    "_bairro",
    "bairro",
    "_zona",
    "zona",
    "_mes",
    "mes",
    "ano_notificacao",
}


def _resolver_coluna_sql(
    campo: str, registro: RegistroCampos, context: str = "filter"
) -> str:
    """Valida o campo contra o registro e mapeia para a expressão/coluna na CTE enr."""
    bruto = campo.strip()
    lower = bruto.lower()
    upper = bruto.upper()

    if lower in ("_ano_epi", "ano_epi"):
        return "_ano_epi"
    if lower in ("_semana_epi", "semana_epi"):
        return "_semana_epi"
    if lower in ("_mes", "mes"):
        return "_mes"
    if lower == "ano_notificacao":
        return "CAST(strftime('%Y', DT_NOTIFIC) AS INTEGER)"
    if upper in ("BAIRRO_REF", "BAIRRO", "_BAIRRO"):
        return "_bairro"
    if upper in ("ZONA", "_ZONA"):
        return "_zona"
    if upper in ("CS_SEXO", "SEXO"):
        if context == "filter":
            return "UPPER(TRIM(CS_SEXO))"
        return "CS_SEXO"
    if upper in ("CLASSI_FIN", "CLASSIFICACAO"):
        return "COALESCE(CLASSI_FIN, 4)"

    if not registro.validar_campo(bruto):
        raise ValueError(
            f"Campo '{campo}' não reconhecido no registro de campos do SIVEP."
        )

    def_campo = registro.obter(bruto)
    return def_campo.campo


def _compilar_condicao(
    cond: Condicao, registro: RegistroCampos
) -> tuple[str, list[Any]]:
    """Compila uma Condicao para predicado SQL com parâmetros posicionais."""
    col = _resolver_coluna_sql(cond.campo, registro, context="filter")
    params: list[Any] = []
    op = cond.operador

    # Normalização de valor para colunas normalizadas em caixa alta (ex: _bairro, _zona)
    valor = cond.valor
    if isinstance(valor, str) and col in ("_bairro", "_zona", "UPPER(TRIM(CS_SEXO))"):
        valor = valor.strip().upper()
    if col == "_bairro" and cond.campo.upper() == "BAIRRO_REF" and isinstance(valor, str):
        try:
            valor = canonical_bairro(valor)
        except ValueError:
            pass

    if op == "=":
        sql = f"{col} = ?"
        params.append(valor)
    elif op == "!=":
        sql = f"{col} != ?"
        params.append(valor)
    elif op == ">":
        sql = f"{col} > ?"
        params.append(valor)
    elif op == ">=":
        sql = f"{col} >= ?"
        params.append(valor)
    elif op == "<":
        sql = f"{col} < ?"
        params.append(valor)
    elif op == "<=":
        sql = f"{col} <= ?"
        params.append(valor)
    elif op == "entre":
        if cond.valor_ate is None:
            raise ValueError("Operador 'entre' requer que 'valor_ate' seja informado.")
        valor_ate = cond.valor_ate
        if isinstance(valor_ate, str) and col in ("_bairro", "_zona", "UPPER(TRIM(CS_SEXO))"):
            valor_ate = valor_ate.strip().upper()
            if col == "_bairro" and cond.campo.upper() == "BAIRRO_REF":
                try:
                    valor_ate = canonical_bairro(valor_ate)
                except ValueError:
                    pass
        sql = f"{col} BETWEEN ? AND ?"
        params.extend([valor, valor_ate])
    elif op == "em":
        valores_raw = cond.valor if isinstance(cond.valor, (list, tuple, set)) else [cond.valor]
        valores = []
        for v in valores_raw:
            if isinstance(v, str) and col in ("_bairro", "_zona", "UPPER(TRIM(CS_SEXO))"):
                v = v.strip().upper()
                if col == "_bairro" and cond.campo.upper() == "BAIRRO_REF":
                    try:
                        v = canonical_bairro(v)
                    except ValueError:
                        pass
                valores.append(v)
            else:
                valores.append(v)
        if not valores:
            sql = "1 = 0"
        else:
            placeholders = ", ".join(["?"] * len(valores))
            sql = f"{col} IN ({placeholders})"
            params.extend(list(valores))
    elif op == "nao_nulo":
        sql = f"({col} IS NOT NULL AND {col} != '')"
    elif op == "nulo":
        sql = f"({col} IS NULL OR {col} = '')"
    else:
        raise ValueError(f"Operador desconhecido: '{op}'")

    return sql, params


def _compilar_idade(idade: IdadeExpressao) -> tuple[str, list[Any]]:
    """Compila IdadeExpressao normalizando unidades e tipos de idade (TP_IDADE)."""
    op = idade.operador
    unidade = idade.unidade
    valor = idade.valor

    if op in ("menor", "menor_igual"):
        sinal = "<" if op == "menor" else "<="
        if unidade == "anos":
            v_anos = valor
            v_meses = valor * 12
            v_dias = valor * 365.25
        elif unidade == "meses":
            v_anos = valor / 12
            v_meses = valor
            v_dias = valor * 30.4375
        else:  # dias
            v_anos = valor / 365.25
            v_meses = valor / 30.4375
            v_dias = valor

        sql = (
            f"((TP_IDADE = 3 AND NU_IDADE_N {sinal} ?) OR "
            f"(TP_IDADE = 2 AND NU_IDADE_N {sinal} ?) OR "
            f"(TP_IDADE = 1 AND NU_IDADE_N {sinal} ?) OR "
            f"(TP_IDADE IS NULL AND NU_IDADE_N {sinal} ?))"
        )
        params: list[Any] = [v_anos, v_meses, v_dias, v_anos]
        return sql, params

    if op in ("maior", "maior_igual"):
        sinal = ">" if op == "maior" else ">="
        if unidade == "anos":
            v_anos = valor
            v_meses = valor * 12
            v_dias = valor * 365.25
        elif unidade == "meses":
            v_anos = valor / 12
            v_meses = valor
            v_dias = valor * 30.4375
        else:  # dias
            v_anos = valor / 365.25
            v_meses = valor / 30.4375
            v_dias = valor

        sql = (
            f"((TP_IDADE = 3 AND NU_IDADE_N {sinal} ?) OR "
            f"(TP_IDADE = 2 AND NU_IDADE_N {sinal} ?) OR "
            f"(TP_IDADE = 1 AND NU_IDADE_N {sinal} ?) OR "
            f"(TP_IDADE IS NULL AND NU_IDADE_N {sinal} ?))"
        )
        params = [v_anos, v_meses, v_dias, v_anos]
        return sql, params

    if op == "exato":
        if unidade == "anos":
            sql = (
                "(CASE WHEN TP_IDADE = 3 OR TP_IDADE IS NULL THEN NU_IDADE_N "
                "WHEN TP_IDADE = 2 THEN CAST(NU_IDADE_N / 12 AS INTEGER) "
                "ELSE 0 END = ?)"
            )
            params = [valor]
            return sql, params

        if unidade == "meses":
            if valor >= 12:
                # SIVEP consolida idades >= 1 ano em anos completos
                sql = (
                    "(CASE WHEN TP_IDADE = 3 OR TP_IDADE IS NULL THEN NU_IDADE_N "
                    "WHEN TP_IDADE = 2 THEN CAST(NU_IDADE_N / 12 AS INTEGER) "
                    "ELSE 0 END = ?)"
                )
                params = [valor // 12]
                return sql, params

            sql = (
                "((TP_IDADE = 2 AND NU_IDADE_N = ?) OR "
                "(TP_IDADE = 1 AND CAST(NU_IDADE_N / 30.4375 AS INTEGER) = ?))"
            )
            params = [valor, valor]
            return sql, params

        # dias
        sql = "(TP_IDADE = 1 AND NU_IDADE_N = ?)"
        params = [valor]
        return sql, params

    if op == "entre":
        if unidade == "meses":
            sql = (
                "((TP_IDADE = 2 AND NU_IDADE_N BETWEEN ? AND ?) OR "
                "(TP_IDADE = 1 AND NU_IDADE_N BETWEEN ? AND ?))"
            )
            params = [
                idade.valor,
                idade.valor_ate,
                idade.valor * 30.4,
                idade.valor_ate * 30.4,
            ]
            return sql, params

        sql = (
            "(CASE WHEN TP_IDADE = 3 OR TP_IDADE IS NULL THEN NU_IDADE_N "
            "WHEN TP_IDADE = 2 THEN CAST(NU_IDADE_N / 12 AS INTEGER) "
            "ELSE 0 END BETWEEN ? AND ?)"
        )
        params = [valor, idade.valor_ate]
        return sql, params

    raise ValueError(f"Operador de idade desconhecido: '{op}'")


def _compilar_tempo(
    tempo: Tempo, data_ancora: dt.date | str | None = None
) -> tuple[str, list[Any]]:
    """Compila a cláusula de tempo (de/até ou relativo)."""
    col = tempo.campo
    params: list[Any] = []
    parts: list[str] = []

    if tempo.de is not None and tempo.ate is not None:
        parts.append(f"{col} BETWEEN ? AND ?")
        params.extend([tempo.de.isoformat(), tempo.ate.isoformat()])
    elif tempo.de is not None:
        parts.append(f"{col} >= ?")
        params.append(tempo.de.isoformat())
    elif tempo.ate is not None:
        parts.append(f"{col} <= ?")
        params.append(tempo.ate.isoformat())

    if tempo.ultimos is not None:
        unidade = tempo.unidade_relativa or "dias"
        if unidade == "dias":
            modifier = f"-{tempo.ultimos} days"
        elif unidade == "semanas":
            modifier = f"-{tempo.ultimos * 7} days"
        elif unidade == "meses":
            modifier = f"-{tempo.ultimos} months"
        elif unidade == "anos":
            modifier = f"-{tempo.ultimos} years"
        else:
            modifier = f"-{tempo.ultimos} days"

        if data_ancora is not None:
            ancora_param = (
                data_ancora.isoformat()
                if hasattr(data_ancora, "isoformat")
                else str(data_ancora)
            )
            parts.append(f"{col} >= date(?, ?)")
            params.extend([ancora_param, modifier])
        else:
            parts.append(f"{col} >= date('now', ?)")
            params.append(modifier)

    sql = " AND ".join(parts)
    return sql, params


def _compilar_medida(
    medida: Medida, cobertura: Cobertura, registro: RegistroCampos
) -> tuple[str, str, list[Any]]:
    """Compila numerador e denominador SQL acompanhados dos parâmetros do SELECT."""
    tipo = medida.tipo
    params: list[Any] = []

    if tipo == "contagem":
        return "COUNT(*) AS numerador", "NULL AS denominador", params

    if tipo == "contagem_condicional":
        cond = medida.condicao or medida.numerador
        if cond is not None:
            c_sql, c_params = _compilar_condicao(cond, registro)
            num_sql = f"SUM(CASE WHEN {c_sql} THEN 1 ELSE 0 END) AS numerador"
            params.extend(c_params)
            campo_base = cond.campo
        elif medida.campo:
            col = _resolver_coluna_sql(medida.campo, registro, context="filter")
            num_sql = f"SUM(CASE WHEN {col} = 1 THEN 1 ELSE 0 END) AS numerador"
            campo_base = medida.campo
        else:
            num_sql = "COUNT(*) AS numerador"
            campo_base = ""

        if cobertura.denominador == "registros_com_campo_valido" and campo_base:
            col_den = _resolver_coluna_sql(campo_base, registro, context="filter")
            ignorados: list[str] = []
            if registro.validar_campo(campo_base):
                ignorados = registro.obter(campo_base).ignorados

            if ignorados:
                placeholders = ", ".join(["?"] * len(ignorados))
                den_sql = (
                    f"SUM(CASE WHEN {col_den} IS NOT NULL AND {col_den} != '' "
                    f"AND {col_den} NOT IN ({placeholders}) THEN 1 ELSE 0 END) AS denominador"
                )
                params.extend(ignorados)
            else:
                den_sql = (
                    f"SUM(CASE WHEN {col_den} IS NOT NULL AND {col_den} != '' "
                    "THEN 1 ELSE 0 END) AS denominador"
                )
        elif medida.denominador is not None:
            d_sql, d_params = _compilar_condicao(medida.denominador, registro)
            den_sql = f"SUM(CASE WHEN {d_sql} THEN 1 ELSE 0 END) AS denominador"
            params.extend(d_params)
        else:
            den_sql = "NULL AS denominador"

        return num_sql, den_sql, params

    if tipo == "razao":
        if medida.numerador is not None:
            n_sql, n_params = _compilar_condicao(medida.numerador, registro)
            num_sql = f"SUM(CASE WHEN {n_sql} THEN 1 ELSE 0 END) AS numerador"
            params.extend(n_params)
        else:
            num_sql = "COUNT(*) AS numerador"

        if medida.denominador is not None:
            d_sql, d_params = _compilar_condicao(medida.denominador, registro)
            den_sql = f"SUM(CASE WHEN {d_sql} THEN 1 ELSE 0 END) AS denominador"
            params.extend(d_params)
        elif cobertura.denominador == "registros_com_campo_valido":
            campo_base = (
                medida.numerador.campo if medida.numerador else (medida.campo or "")
            )
            col_den = (
                _resolver_coluna_sql(campo_base, registro, context="filter")
                if campo_base
                else "1"
            )
            ignorados = (
                registro.obter(campo_base).ignorados
                if (campo_base and registro.validar_campo(campo_base))
                else []
            )
            if ignorados:
                placeholders = ", ".join(["?"] * len(ignorados))
                den_sql = (
                    f"SUM(CASE WHEN {col_den} IS NOT NULL AND {col_den} != '' "
                    f"AND {col_den} NOT IN ({placeholders}) THEN 1 ELSE 0 END) AS denominador"
                )
                params.extend(ignorados)
            else:
                den_sql = (
                    f"SUM(CASE WHEN {col_den} IS NOT NULL AND {col_den} != '' "
                    "THEN 1 ELSE 0 END) AS denominador"
                )
        else:
            den_sql = "COUNT(*) AS denominador"

        return num_sql, den_sql, params

    if tipo in ("media", "duracao_media", "minimo", "maximo"):
        campo_med = medida.campo or "NU_IDADE_N"
        if campo_med.upper() in ("NU_IDADE_N", "IDADE_ANOS", "IDADE"):
            col = (
                "(CASE WHEN TP_IDADE = 3 OR TP_IDADE IS NULL THEN NU_IDADE_N "
                "WHEN TP_IDADE = 2 THEN NU_IDADE_N / 12.0 "
                "WHEN TP_IDADE = 1 THEN NU_IDADE_N / 365.25 ELSE 0 END)"
            )
        else:
            col = _resolver_coluna_sql(campo_med, registro, context="filter")

        func = (
            "AVG"
            if tipo in ("media", "duracao_media")
            else ("MIN" if tipo == "minimo" else "MAX")
        )
        return f"{func}({col}) AS numerador", "NULL AS denominador", params

    raise ValueError(f"Tipo de medida desconhecido: '{tipo}'")


def _compilar_dimensao(
    dim: Dimensao, registro: RegistroCampos
) -> tuple[str, str, str]:
    """Retorna (select_expr, alias, group_expr) para uma Dimensao."""
    lower = dim.campo.lower()
    upper = dim.campo.upper()

    if lower in ("ano_epi", "_ano_epi"):
        return "_ano_epi", dim.campo, "_ano_epi"
    if lower in ("semana_epi", "_semana_epi"):
        return "_semana_epi", dim.campo, "_semana_epi"
    if lower in ("mes", "_mes"):
        return "_mes", dim.campo, "_mes"
    if lower == "ano_notificacao":
        expr = "CAST(strftime('%Y', DT_NOTIFIC) AS INTEGER)"
        return expr, dim.campo, expr
    if upper in ("BAIRRO_REF", "BAIRRO", "_BAIRRO"):
        return "_bairro", dim.campo, "_bairro"
    if upper in ("ZONA", "_ZONA"):
        return "_zona", dim.campo, "_zona"
    if upper in ("CS_SEXO", "SEXO"):
        return "CS_SEXO", dim.campo, "CS_SEXO"
    if upper in ("CLASSI_FIN", "CLASSIFICACAO"):
        return "COALESCE(CLASSI_FIN, 4)", dim.campo, "COALESCE(CLASSI_FIN, 4)"

    if upper in ("DT_SIN_PRI", "DT_NOTIFIC", "DT_EVOLUCA", "DT_INTERNA", "DT_ENTUTI"):
        if dim.granularidade == "dia":
            expr = f"strftime('%Y-%m-%d', {upper})"
        elif dim.granularidade == "mes":
            expr = f"strftime('%Y-%m', {upper})"
        elif dim.granularidade == "ano":
            expr = f"CAST(strftime('%Y', {upper}) AS INTEGER)"
        elif dim.granularidade == "semana_epi":
            expr = "_semana_epi"
        else:
            expr = upper
        return expr, dim.campo, expr

    if not registro.validar_campo(dim.campo):
        raise ValueError(
            f"Campo '{dim.campo}' não reconhecido no registro de campos do SIVEP."
        )

    def_c = registro.obter(dim.campo)
    return def_c.campo, dim.campo, def_c.campo


def compilar_query_spec_sql(
    spec: QuerySpec,
    registro: RegistroCampos | None = None,
    data_ancora: dt.date | str | None = None,
) -> tuple[str, list[Any]]:
    """
    Compila QuerySpec em SQL parametrizado SQLite sobre tabela casos_srag enriquecida.

    Retorna:
        tuple[str, list[Any]]: (consulta_sql, lista_de_parametros)
    """
    if not isinstance(spec, QuerySpec):
        spec = QuerySpec.model_validate(spec)

    if registro is None:
        registro = obter_registro_campos()

    data_base = (
        spec.tempo.campo if (spec.tempo is not None and spec.tempo.campo) else "DT_SIN_PRI"
    )

    cte = (
        "WITH base AS ("
        f"SELECT *, {ANO_EPI_SQL} AS _ano_epi FROM casos_srag"
        "), enr AS ("
        "SELECT *, "
        f"{SEMANA_EPI_SQL} AS _semana_epi, "
        f"{BAIRRO_SQL} AS _bairro, "
        f"{ZONA_SQL} AS _zona, "
        f"strftime('%m', {data_base}) AS _mes "
        "FROM base"
        ")"
    )

    dim_selects: list[str] = []
    dim_group_exprs: list[str] = []
    for dim in spec.dimensoes:
        s_expr, alias, g_expr = _compilar_dimensao(dim, registro)
        dim_selects.append(f"{s_expr} AS {alias}")
        dim_group_exprs.append(g_expr)

    num_sql, den_sql, select_params = _compilar_medida(
        spec.medida, spec.cobertura, registro
    )

    select_parts = list(dim_selects)
    select_parts.append(num_sql)
    select_parts.append(den_sql)
    select_parts.append("COUNT(*) AS _n")

    where_clauses: list[str] = []
    where_params: list[Any] = []

    for filtro in spec.filtros:
        f_sql, f_params = _compilar_condicao(filtro, registro)
        where_clauses.append(f_sql)
        where_params.extend(f_params)

    if spec.idade is not None:
        id_sql, id_params = _compilar_idade(spec.idade)
        where_clauses.append(id_sql)
        where_params.extend(id_params)

    if spec.tempo is not None:
        t_sql, t_params = _compilar_tempo(spec.tempo, data_ancora=data_ancora)
        if t_sql:
            where_clauses.append(t_sql)
            where_params.extend(t_params)

    sql = f"{cte} SELECT {', '.join(select_parts)} FROM enr"
    if where_clauses:
        sql += f" WHERE {' AND '.join(where_clauses)}"
    if dim_group_exprs:
        sql += f" GROUP BY {', '.join(dim_group_exprs)}"

    params = select_params + where_params
    return sql, params


__all__ = ["compilar_query_spec_sql"]
