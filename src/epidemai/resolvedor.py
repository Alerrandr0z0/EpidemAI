"""
Módulo resolvedor de intenção analítica e segmentação de orações (epidemai.resolvedor).

Converte perguntas em linguagem natural em QuerySpec estruturados via regras explícitas
e extração determinística de slots, além de prover funções de segmentação de turnos compostos.
"""
from __future__ import annotations

import re
from typing import Any

from pydantic import PrivateAttr

from .campos_ativos import Filtros, Periodo
from .intencao import spec_de_campos_ativos
from .query_spec import Condicao, Dimensao, QuerySpec
from .parametrizacao import parametrizar_span
from .vocabulario import Escopo, MetricaID

__all__ = [
    "QuerySpecCompat",
    "_DimensaoCompat",
    "_FiltrosCompat",
    "dividir_oracoes",
    "resolver_consulta_analitica",
]


class _DimensaoCompat(Dimensao):
    def __eq__(self, other: Any) -> bool:
        if hasattr(other, "value"):
            return self.campo == other.value
        if isinstance(other, str):
            return self.campo == other
        return super().__eq__(other)


class _FiltrosCompat(list):
    def __init__(self, condicoes: list[Condicao], f: Filtros):
        super().__init__(condicoes)
        self._f = f

    def model_copy(self, deep: bool = True) -> Filtros:
        return self._f.model_copy(deep=deep)

    @property
    def bairros(self) -> list[str]:
        return self._f.bairros

    @property
    def sexo(self) -> str | None:
        return self._f.sexo

    @property
    def anos_epi(self) -> list[int]:
        return self._f.anos_epi

    @property
    def classi_fin(self) -> list[int]:
        return self._f.classi_fin

    @property
    def gravidade(self) -> list[str]:
        return self._f.gravidade

    @property
    def idade_anos(self) -> int | None:
        return self._f.idade_anos

    @property
    def idade_min(self) -> int | None:
        return self._f.idade_min

    @property
    def idade_max(self) -> int | None:
        return self._f.idade_max

    @property
    def faixa_etaria(self) -> str | None:
        return self._f.faixa_etaria

    @property
    def periodo(self) -> Periodo | None:
        return self._f.periodo


class QuerySpecCompat(QuerySpec):
    _metrica: Any = PrivateAttr(default=None)
    _filtros_compat: Any = PrivateAttr(default=None)

    @property
    def filtros(self) -> Any:
        return self._filtros_compat if self._filtros_compat is not None else self.__dict__.get("filtros", [])

    @property
    def metrica(self) -> Any:
        return self._metrica


def _resolver_metrica_efetiva(
    pergunta: str, filtros: Any, metrica: MetricaID | None
) -> MetricaID | None:
    """Resolve métrica padrão quando há coorte válida sem palavra explícita de métrica."""
    if metrica is not None:
        return metrica
    return None


def _empacotar_spec_compat(
    spec: QuerySpec, metrica: MetricaID, filtros: Any
) -> QuerySpecCompat:
    """Constrói wrapper compatível preservando acesso legado a filtros e métrica."""
    dimensoes_compat = [
        _DimensaoCompat(campo=d.campo, granularidade=d.granularidade)
        for d in spec.dimensoes
    ]
    filtros_compat = _FiltrosCompat(spec.filtros, filtros)
    spec_compat = QuerySpecCompat.model_construct(
        contrato_versao=spec.contrato_versao,
        escopo=spec.escopo,
        medida=spec.medida,
        dimensoes=dimensoes_compat,
        filtros=filtros_compat,
        idade=spec.idade,
        tempo=spec.tempo,
        cobertura=spec.cobertura,
        ordenacao=spec.ordenacao,
        limite=spec.limite,
        proveniencia_intencao=spec.proveniencia_intencao,
    )
    spec_compat._metrica = metrica
    spec_compat._filtros_compat = filtros_compat
    return spec_compat


def resolver_consulta_analitica(
    pergunta: str,
    classificador: Any = None,
) -> tuple[QuerySpec | None, list[str], str | None]:
    """Resolve a pergunta em um contrato QuerySpec via regras e slots determinísticos.

    Retorna (spec, dominios_nao_suportados, motivo_erro).
    """
    # Argumento legado preservado apenas para compatibilidade de assinatura.
    # Nunca executar um classificador injetado ou implícito.
    intencao = parametrizar_span(pergunta)

    # 1. Se detectou domínios proibidos (vacina, comorbidade, etc.), falha fechado com a lista
    if intencao.dominios_nao_suportados:
        return None, intencao.dominios_nao_suportados, "criterios_nao_atendidos"
    if intencao.erro:
        return None, intencao.sobras, intencao.erro

    # 2. Extrai slots fechados
    filtros = intencao.filtros
    dimensoes_ext = intencao.dimensoes
    ordenacao_ext = intencao.ordenacao
    limite_ext = intencao.limite

    # 3. Métrica identificada ou default canônico para coortes
    metrica = _resolver_metrica_efetiva(pergunta, filtros, intencao.metrica)
    if metrica is None:
        return None, [], "consulta_invalida"

    dimensoes = dimensoes_ext
    spec = spec_de_campos_ativos(
        filtros=filtros,
        metrica=metrica,
        dimensoes=dimensoes,
        ordenacao=ordenacao_ext,
        limite=limite_ext,
        escopo=Escopo(agravo="SRAG", territorio="Mossoró", fonte="2A"),
    )
    return _empacotar_spec_compat(spec, metrica, filtros), [], None


def dividir_oracoes(pergunta: str) -> list[str]:
    """Divide uma pergunta composta em orações independentes."""
    partes = [p.strip() for p in re.split(r"[?;]+|(?:\.+(?:\s+|$))", pergunta or "") if p.strip()]
    return partes or ([pergunta.strip()] if pergunta and pergunta.strip() else [])
