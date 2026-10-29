"""
PONTE DE INTENÇÃO E TRADUÇÃO DE CAMPOS ATIVOS PARA QUERYSPEC
============================================================
Converte o estado conversacional estruturado (campos ativos e intenção analítica)
no contrato declarativo composicional QuerySpec.
"""
from __future__ import annotations

from typing import Any, Sequence

from epidemai.campos_ativos import Filtros
from epidemai.query_spec import (
    Condicao,
    Dimensao,
    Escopo,
    IdadeExpressao,
    Medida,
    ProvenienciaIntencao,
    QuerySpec,
    Tempo,
)
from epidemai.vocabulario import (
    CATALOGO_METRICAS,
    CATALOGO_VERSAO,
    DefinicaoMetrica,
    DimensaoID,
    MetricaID,
    Ordenacao,
)


def medida_de(metrica: MetricaID) -> Medida:
    """Mapeia cada MetricaID para a Medida composicional correspondente."""
    if metrica == MetricaID.CASOS_NOTIFICADOS:
        return Medida(tipo="contagem")
    if metrica == MetricaID.CASOS_CONFIRMADOS:
        return Medida(
            tipo="contagem_condicional",
            condicao=Condicao(campo="CLASSI_FIN", operador="em", valor=[1, 5]),
        )
    if metrica == MetricaID.OBITOS_TOTAIS:
        return Medida(
            tipo="contagem_condicional",
            condicao=Condicao(campo="EVOLUCAO", operador="=", valor=2),
        )
    if metrica == MetricaID.INTERNACOES_UTI:
        return Medida(
            tipo="contagem_condicional",
            condicao=Condicao(campo="UTI", operador="=", valor=1),
        )
    if metrica == MetricaID.HOSPITALIZACOES_TOTAIS:
        return Medida(
            tipo="contagem_condicional",
            condicao=Condicao(campo="HOSPITAL", operador="=", valor=1),
        )
    if metrica == MetricaID.SUPORTE_VENTILATORIO:
        return Medida(
            tipo="contagem_condicional",
            condicao=Condicao(campo="SUPORT_VEN", operador="em", valor=[1, 2]),
        )
    if metrica == MetricaID.LETALIDADE_ENCERRADOS:
        return Medida(
            tipo="razao",
            numerador=Condicao(campo="EVOLUCAO", operador="=", valor=2),
            denominador=Condicao(campo="EVOLUCAO", operador="em", valor=[1, 2]),
            unidade="%",
        )
    if metrica == MetricaID.LETALIDADE_NOTIFICADOS:
        return Medida(
            tipo="razao",
            numerador=Condicao(campo="EVOLUCAO", operador="=", valor=2),
            denominador=None,
            unidade="%",
        )
    if metrica == MetricaID.TAXA_UTI_HOSPITALIZADOS:
        return Medida(
            tipo="razao",
            numerador=Condicao(campo="UTI", operador="=", valor=1),
            denominador=Condicao(campo="HOSPITAL", operador="=", valor=1),
            unidade="%",
        )
    raise ValueError(f"Métrica não mapeada para QuerySpec: {metrica}")


def spec_de_campos_ativos(
    filtros: Filtros,
    metrica: MetricaID,
    dimensoes: Sequence[DimensaoID | str] | None = None,
    ordenacao: Ordenacao | None = None,
    limite: int | None = None,
    escopo: Escopo | None = None,
) -> QuerySpec:
    """
    Materializa uma especificação QuerySpec a partir dos campos conversacionais ativos.

    Opera sobre a camada dialógica (Filtros, MetricaID, dimensões e ordenação),
    atribuindo proveniência com via="gramatica".
    """
    medida = medida_de(metrica)

    filtros_spec: list[Condicao] = []

    if filtros.anos_epi:
        filtros_spec.append(
            Condicao(campo="ano_epi", operador="em", valor=list(filtros.anos_epi))
        )

    if filtros.bairros:
        filtros_spec.append(
            Condicao(campo="bairro", operador="em", valor=list(filtros.bairros))
        )

    if filtros.classi_fin:
        filtros_spec.append(
            Condicao(campo="classi_fin", operador="em", valor=list(filtros.classi_fin))
        )

    for g in filtros.gravidade:
        if g == "uti":
            filtros_spec.append(Condicao(campo="UTI", operador="=", valor=1))
        elif g == "internacao":
            filtros_spec.append(Condicao(campo="HOSPITAL", operador="=", valor=1))
        elif g == "ventilacao":
            filtros_spec.append(Condicao(campo="SUPORT_VEN", operador="em", valor=[1, 2]))

    if filtros.sexo:
        filtros_spec.append(
            Condicao(campo="sexo", operador="=", valor=filtros.sexo)
        )

    # Idade expressa
    idade: IdadeExpressao | None = None
    if filtros.faixa_etaria == "menor_2":
        idade = IdadeExpressao(operador="menor", valor=2, unidade="anos")
    elif filtros.faixa_etaria == "idoso_60_mais":
        idade = IdadeExpressao(operador="maior_igual", valor=60, unidade="anos")
    elif filtros.idade_anos is not None:
        idade = IdadeExpressao(
            operador="exato", valor=filtros.idade_anos, unidade="anos"
        )
    elif filtros.idade_min is not None and filtros.idade_max is not None:
        idade = IdadeExpressao(
            operador="entre",
            valor=filtros.idade_min,
            valor_ate=filtros.idade_max,
            unidade="anos",
        )
    elif filtros.idade_min is not None:
        idade = IdadeExpressao(
            operador="maior_igual", valor=filtros.idade_min, unidade="anos"
        )
    elif filtros.idade_max is not None:
        idade = IdadeExpressao(
            operador="menor_igual", valor=filtros.idade_max, unidade="anos"
        )

    # Período temporal
    tempo: Tempo | None = None
    if filtros.periodo is not None:
        campo_data = (
            "DT_SIN_PRI" if filtros.periodo.base == "sintomas" else "DT_NOTIFIC"
        )
        tempo = Tempo(
            campo=campo_data,
            de=filtros.periodo.de,
            ate=filtros.periodo.ate,
        )

    dimensoes_spec: list[Dimensao] = [
        Dimensao(campo=d.value if isinstance(d, DimensaoID) else str(d))
        for d in (dimensoes or [])
    ]

    return QuerySpec(
        escopo=escopo or Escopo(),
        medida=medida,
        dimensoes=dimensoes_spec,
        filtros=filtros_spec,
        idade=idade,
        tempo=tempo,
        ordenacao=ordenacao,
        limite=limite,
        proveniencia_intencao=ProvenienciaIntencao(via="gramatica"),
    )


def _normalizar_para_tupla(obj: Any) -> Any:
    if isinstance(obj, dict):
        return tuple(
            sorted(
                (k, _normalizar_para_tupla(v))
                for k, v in obj.items()
                if k != "unidade"
            )
        )
    if isinstance(obj, list):
        try:
            return tuple(sorted(_normalizar_para_tupla(v) for v in obj))
        except TypeError:
            return tuple(_normalizar_para_tupla(v) for v in obj)
    return obj


def _chave_medida(medida: Medida) -> tuple:
    return _normalizar_para_tupla(medida.model_dump())


_DEFINICAO_POR_MEDIDA: dict[tuple, DefinicaoMetrica] = {
    _chave_medida(medida_de(m)): CATALOGO_METRICAS[m.value]
    for m in MetricaID
    if m.value in CATALOGO_METRICAS
}


def definicao_de_medida(spec: QuerySpec) -> DefinicaoMetrica:
    """
    Retorna a definição do catálogo correspondente à medida da consulta
    ou uma DefinicaoMetrica sintética caso não haja correspondência no catálogo.
    """
    chave = _chave_medida(spec.medida)
    if chave in _DEFINICAO_POR_MEDIDA:
        return _DEFINICAO_POR_MEDIDA[chave]

    tipo_medida = spec.medida.tipo
    unidade = spec.medida.unidade or (
        "casos"
        if tipo_medida.startswith("contagem")
        else ("%" if tipo_medida == "razao" else "")
    )
    rot_num = (
        f"{tipo_medida} ({spec.medida.campo})"
        if spec.medida.campo
        else tipo_medida
    )
    return DefinicaoMetrica(
        id=tipo_medida,
        rotulo=tipo_medida,
        descricao=f"Medida sintética: {tipo_medida}",
        tipo=tipo_medida if tipo_medida in ("contagem", "taxa", "proporcao") else "contagem",  # type: ignore[arg-type]
        unidade=unidade,
        fonte_definicao="SIVEP-Gripe",
        rotulo_numerador=rot_num,
        rotulo_denominador="denominador" if tipo_medida == "razao" else None,
    )


def motivo_denominador_zero(spec: QuerySpec) -> str:
    """
    Retorna o motivo padronizado quando o denominador de uma razão é zero.
    """
    defn = definicao_de_medida(spec)
    if defn.id == MetricaID.LETALIDADE_ENCERRADOS.value:
        return "sem_casos_encerrados"
    if defn.id == MetricaID.LETALIDADE_NOTIFICADOS.value:
        return "sem_casos_notificados"
    if defn.id == MetricaID.TAXA_UTI_HOSPITALIZADOS.value:
        return "sem_hospitalizacoes"
    return "denominador_zero"


__all__ = [
    "definicao_de_medida",
    "medida_de",
    "motivo_denominador_zero",
    "spec_de_campos_ativos",
]
