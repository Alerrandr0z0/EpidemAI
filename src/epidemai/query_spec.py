"""
CONTRATO PYDANTIC TIPADO QUERYSPEC (CAMADA DE CONSULTA ABERTA, v1.0.0)
=====================================================================
Contrato declarativo e tipado para consultas epidemiológicas sobre SRAG.
Substitui o contrato enum-locked da Fatia 2 por uma especificação genérica,
componível e validada via Pydantic v2 com extra="forbid".
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from epidemai.vocabulario import (
    VALID_CLASSI_FIN,
    Escopo,
    Ordenacao,
    canonical_bairro,
)

CONTRATO_VERSAO_QUERY_SPEC: Final[Literal["1.0.0"]] = "1.0.0"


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

    @model_validator(mode="after")
    def _valida_condicao(self) -> Condicao:
        if self.operador in ("nulo", "nao_nulo"):
            return self

        campo_norm = self.campo.strip().lower()

        # 1. Bairro / Bairro_Ref canonicalization and validation
        if campo_norm in ("bairro", "bairro_ref"):
            if self.operador == "em":
                if isinstance(self.valor, (list, tuple, set)):
                    self.valor = [canonical_bairro(v) for v in self.valor]
                elif self.valor is not None:
                    self.valor = [canonical_bairro(self.valor)]
            elif self.operador in ("=", "!="):
                if self.valor is not None:
                    self.valor = canonical_bairro(self.valor)
            elif self.operador == "entre":
                if self.valor is not None:
                    self.valor = canonical_bairro(self.valor)
                if self.valor_ate is not None:
                    self.valor_ate = canonical_bairro(self.valor_ate)

        # 2. Sexo validation (case-insensitive "sexo" -> valor ∈ {M, F, I})
        elif campo_norm == "sexo":
            validos_sexo = {"M", "F", "I"}
            if self.operador == "em":
                if isinstance(self.valor, (list, tuple, set)):
                    for v in self.valor:
                        if not isinstance(v, str) or v.strip().upper() not in validos_sexo:
                            raise ValueError(
                                f"Valor de sexo inválido: '{v}'. Deve ser 'M', 'F' ou 'I'."
                            )
                elif self.valor is not None:
                    if (
                        not isinstance(self.valor, str)
                        or self.valor.strip().upper() not in validos_sexo
                    ):
                        raise ValueError(
                            f"Valor de sexo inválido: '{self.valor}'. Deve ser 'M', 'F' ou 'I'."
                        )
            elif self.operador in ("=", "!="):
                if self.valor is not None:
                    if (
                        not isinstance(self.valor, str)
                        or self.valor.strip().upper() not in validos_sexo
                    ):
                        raise ValueError(
                            f"Valor de sexo inválido: '{self.valor}'. Deve ser 'M', 'F' ou 'I'."
                        )
            elif self.operador == "entre":
                for v in (self.valor, self.valor_ate):
                    if v is not None and (
                        not isinstance(v, str) or v.strip().upper() not in validos_sexo
                    ):
                        raise ValueError(
                            f"Valor de sexo inválido: '{v}'. Deve ser 'M', 'F' ou 'I'."
                        )

        # 3. Classi_fin validation (ints ⊆ VALID_CLASSI_FIN, sem duplicatas)
        elif campo_norm in ("classi_fin", "classificacao"):
            if self.operador == "em":
                if not isinstance(self.valor, (list, tuple, set)):
                    raise ValueError("Operador 'em' para classi_fin requer lista ou coleção")
                int_vals = []
                for v in self.valor:
                    try:
                        iv = int(v)
                    except (ValueError, TypeError):
                        raise ValueError(f"Valor de classi_fin inválido: {v}")
                    if iv not in VALID_CLASSI_FIN:
                        raise ValueError(f"classi_fin fora do domínio {VALID_CLASSI_FIN}: {v}")
                    int_vals.append(iv)
                if len(set(int_vals)) != len(int_vals):
                    raise ValueError("classi_fin não pode conter valores duplicados")
            elif self.operador in ("=", "!="):
                if self.valor is not None:
                    try:
                        iv = int(self.valor)
                    except (ValueError, TypeError):
                        raise ValueError(f"Valor de classi_fin inválido: {self.valor}")
                    if iv not in VALID_CLASSI_FIN:
                        raise ValueError(
                            f"classi_fin fora do domínio {VALID_CLASSI_FIN}: {self.valor}"
                        )
            elif self.operador == "entre":
                for v in (self.valor, self.valor_ate):
                    if v is not None:
                        try:
                            iv = int(v)
                        except (ValueError, TypeError):
                            raise ValueError(f"Valor de classi_fin inválido: {v}")
                        if iv not in VALID_CLASSI_FIN:
                            raise ValueError(
                                f"classi_fin fora do domínio {VALID_CLASSI_FIN}: {v}"
                            )

        return self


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

    via: Literal["gramatica", "planner"]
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
    limite: int | None = Field(default=None, ge=1, le=1000)
    cobertura: Cobertura = Field(default_factory=Cobertura)
    proveniencia_intencao: ProvenienciaIntencao = Field(
        default_factory=lambda: ProvenienciaIntencao(via="planner")
    )

    @model_validator(mode="after")
    def _valida_query_spec(self) -> QuerySpec:
        # 1. Limite range 1..1000
        if self.limite is not None and not (1 <= self.limite <= 1000):
            raise ValueError(f"limite deve estar entre 1 e 1000, recebido {self.limite}")

        # 2. Dimensoes sem campo duplicado
        if self.dimensoes:
            campos_dim = [d.campo.strip().lower() for d in self.dimensoes]
            if len(set(campos_dim)) != len(campos_dim):
                raise ValueError("dimensoes não pode conter campos duplicados")

        # 3. anos_epi XOR tempo
        tempo_ativo = (
            self.tempo is not None
            and (
                self.tempo.de is not None
                or self.tempo.ate is not None
                or self.tempo.ultimos is not None
            )
        )
        tem_ano_epi = any(
            c.campo.strip().lower() in ("ano_epi", "_ano_epi", "anos_epi")
            for c in self.filtros
        )
        if tempo_ativo and tem_ano_epi:
            raise ValueError("use anos_epi ou tempo, não ambos")

        # 4. ordenacao.campo ∈ {"valor", "numerador", "denominador"} ∪ {d.campo for d in dimensoes}
        if self.ordenacao is not None and self.ordenacao.campo:
            ord_campo = self.ordenacao.campo.strip().lower()
            campos_permitidos = {"valor", "numerador", "denominador"}
            for d in self.dimensoes:
                c = d.campo.strip().lower()
                campos_permitidos.add(c)
                if c in ("ano_epi", "_ano_epi"):
                    campos_permitidos.add("ano_epi")
                    campos_permitidos.add("_ano_epi")
                if c in ("cs_sexo", "sexo"):
                    campos_permitidos.add("sexo")
                    campos_permitidos.add("cs_sexo")
                if c in ("bairro", "bairro_ref"):
                    campos_permitidos.add("bairro")
                    campos_permitidos.add("bairro_ref")
            if ord_campo not in campos_permitidos:
                raise ValueError(
                    f"ordenacao.campo '{self.ordenacao.campo}' deve pertencer a "
                    f"{{'valor', 'numerador', 'denominador'}} ou às dimensões da consulta."
                )

        return self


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
