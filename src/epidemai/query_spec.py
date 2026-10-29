"""
CONTRATO PYDANTIC TIPADO QUERYSPEC (CAMADA DE CONSULTA ABERTA, v1.0.0)
=====================================================================
Contrato declarativo e tipado para consultas epidemiológicas sobre SRAG.
Substitui o contrato enum-locked da Fatia 2 por uma especificação genérica,
componível e validada via Pydantic v2 com extra="forbid".
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from epidemai.vocabulario import Escopo, Ordenacao

CONTRATO_VERSAO_QUERY_SPEC = "1.0.0"


class _ModeloFechado(BaseModel):
    """Modelo base com rejeição estrita de campos extras."""

    model_config = ConfigDict(extra="forbid")


class IdadeExpressao(_ModeloFechado):
    """Expressão estruturada de idade eliminando conflito entre faixa e exato."""

    operador: Literal["exato", "menor", "menor_igual", "maior", "maior_igual", "entre"]
    valor: int = Field(ge=0)
    unidade: Literal["dias", "meses", "anos"]
    valor_ate: int | None = Field(default=None, ge=0)
    unidade_ate: Literal["dias", "meses", "anos"] | None = None

    @model_validator(mode="after")
    def _valida_entre(self) -> IdadeExpressao:
        if self.operador == "entre":
            if self.valor_ate is None:
                raise ValueError("Operador 'entre' requer 'valor_ate'")
            if self.valor > self.valor_ate:
                raise ValueError(
                    f"valor ({self.valor}) deve ser menor ou igual a valor_ate ({self.valor_ate})"
                )
        return self


class Condicao(_ModeloFechado):
    """Predicado ou condição parametrizada para filtros e agregações condicionais."""

    campo: str
    operador: Literal["=", "!=", ">", ">=", "<", "<=", "entre", "em", "nao_nulo", "nulo"]
    valor: Any = None
    valor_ate: Any = None
    unidade: str | None = None


class Medida(_ModeloFechado):
    """Especificação da medida estatística ou métrica analítica."""

    tipo: Literal[
        "contagem",
        "contagem_condicional",
        "razao",
        "media",
        "minimo",
        "maximo",
        "duracao_media",
    ]
    campo: str | None = None
    condicao: Condicao | None = None
    numerador: Condicao | None = None
    denominador: Condicao | None = None
    unidade: str | None = None


class Dimensao(_ModeloFechado):
    """Eixo de agrupamento (GROUP BY) da consulta."""

    campo: str
    granularidade: Literal[
        "dia",
        "semana_epi",
        "mes",
        "trimestre",
        "semestre",
        "ano",
    ] | None = None


class Tempo(_ModeloFechado):
    """Filtro e granularidade temporal da consulta analítica."""

    campo: Literal[
        "DT_SIN_PRI",
        "DT_NOTIFIC",
        "DT_EVOLUCA",
        "DT_INTERNA",
        "DT_ENTUTI",
    ] = "DT_SIN_PRI"
    granularidade: Literal[
        "dia",
        "semana_epi",
        "mes",
        "trimestre",
        "semestre",
        "ano",
    ] | None = None
    de: dt.date | None = None
    ate: dt.date | None = None
    ultimos: int | None = None
    unidade_relativa: Literal["dias", "semanas", "meses", "anos"] | None = None


class Cobertura(_ModeloFechado):
    """Parâmetros de cobertura, denominador e tratamento de ignorados."""

    denominador: Literal["todos", "registros_com_campo_valido"] = "todos"
    tratar_ignorados: Literal["excluir", "incluir_como_categoria"] = "excluir"
    n_denominador: int | None = None


class ProvenienciaIntencao(_ModeloFechado):
    """Auditoria de proveniência do parse da intenção do usuário."""

    via: Literal["gramatica", "planner", "adaptador_legado"]
    termos_consumidos: list[str] = Field(default_factory=list)
    termos_nao_resolvidos: list[str] = Field(default_factory=list)
    confianca: float = 1.0


class QuerySpec(_ModeloFechado):
    """Contrato tipado central para consultas analíticas sobre SRAG."""

    contrato_versao: Literal["1.0.0"] = CONTRATO_VERSAO_QUERY_SPEC
    escopo: Escopo = Field(default_factory=Escopo)
    medida: Medida
    dimensoes: list[Dimensao] = Field(default_factory=list)
    filtros: list[Condicao] = Field(default_factory=list)
    idade: IdadeExpressao | None = None
    tempo: Tempo | None = None
    ordenacao: Ordenacao | None = None
    limite: int | None = None
    cobertura: Cobertura = Field(default_factory=Cobertura)
    proveniencia_intencao: ProvenienciaIntencao = Field(
        default_factory=lambda: ProvenienciaIntencao(via="planner")
    )


__all__ = [
    "CONTRATO_VERSAO_QUERY_SPEC",
    "Cobertura",
    "Condicao",
    "Dimensao",
    "Escopo",
    "IdadeExpressao",
    "Medida",
    "Ordenacao",
    "ProvenienciaIntencao",
    "QuerySpec",
    "Tempo",
]
