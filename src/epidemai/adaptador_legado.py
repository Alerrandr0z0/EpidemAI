"""
ADAPTADOR DE PARIDADE ENTRE CONTRATO Consulta v0.1 E QuerySpec v1.0.0
=====================================================================
Permite a execução transparente do contrato legado de consultas v0.1
por meio do compilador e executor genérico de QuerySpec, garantindo
estrita paridade epidemiológica, formal e de resultados.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from epidemai.consulta import (
    CATALOGO_METRICAS,
    CATALOGO_VERSAO,
    CONTRATO_VERSAO,
    Consulta,
    MetricaID,
    _avaliar_avisos_temporais,
    _motivo_denominador_zero,
    obter_proveniencia,
)
from epidemai.executor_generico import executar_query_spec_local
from epidemai.query_spec import (
    Condicao,
    Dimensao,
    IdadeExpressao,
    Medida,
    ProvenienciaIntencao,
    QuerySpec,
    Tempo,
)


def _mapear_metrica(metrica: MetricaID) -> Medida:
    """Mapeia cada MetricaID do contrato Consulta v0.1 para a Medida composicional correspondente."""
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


def converter_consulta_para_query_spec(consulta: Consulta | dict[str, Any]) -> QuerySpec:
    """
    Converte uma instância do contrato Consulta (v0.1) em uma especificação QuerySpec (v1.0.0).

    Mapeia metricas enum-locked para Medida, filtros para Condicoes e IdadeExpressao,
    preservando escopo, dimensões e ordenação.
    """
    if not isinstance(consulta, Consulta):
        consulta = Consulta.model_validate(consulta)

    medida = _mapear_metrica(consulta.metrica)

    filtros_spec: list[Condicao] = []

    if consulta.filtros.anos_epi:
        filtros_spec.append(
            Condicao(campo="ano_epi", operador="em", valor=list(consulta.filtros.anos_epi))
        )

    if consulta.filtros.bairros:
        filtros_spec.append(
            Condicao(campo="bairro", operador="em", valor=list(consulta.filtros.bairros))
        )

    if consulta.filtros.classi_fin:
        filtros_spec.append(
            Condicao(campo="classi_fin", operador="em", valor=list(consulta.filtros.classi_fin))
        )

    for g in consulta.filtros.gravidade:
        if g == "uti":
            filtros_spec.append(Condicao(campo="UTI", operador="=", valor=1))
        elif g == "internacao":
            filtros_spec.append(Condicao(campo="HOSPITAL", operador="=", valor=1))
        elif g == "ventilacao":
            filtros_spec.append(Condicao(campo="SUPORT_VEN", operador="em", valor=[1, 2]))

    if consulta.filtros.sexo:
        filtros_spec.append(
            Condicao(campo="sexo", operador="=", valor=consulta.filtros.sexo)
        )

    # Idade expressa
    idade: IdadeExpressao | None = None
    if consulta.filtros.faixa_etaria == "menor_2":
        idade = IdadeExpressao(operador="menor", valor=2, unidade="anos")
    elif consulta.filtros.faixa_etaria == "idoso_60_mais":
        idade = IdadeExpressao(operador="maior_igual", valor=60, unidade="anos")
    elif consulta.filtros.idade_anos is not None:
        idade = IdadeExpressao(
            operador="exato", valor=consulta.filtros.idade_anos, unidade="anos"
        )
    elif (
        consulta.filtros.idade_min is not None and consulta.filtros.idade_max is not None
    ):
        idade = IdadeExpressao(
            operador="entre",
            valor=consulta.filtros.idade_min,
            valor_ate=consulta.filtros.idade_max,
            unidade="anos",
        )
    elif consulta.filtros.idade_min is not None:
        idade = IdadeExpressao(
            operador="maior_igual", valor=consulta.filtros.idade_min, unidade="anos"
        )
    elif consulta.filtros.idade_max is not None:
        idade = IdadeExpressao(
            operador="menor_igual", valor=consulta.filtros.idade_max, unidade="anos"
        )

    # Período temporal
    tempo: Tempo | None = None
    if consulta.filtros.periodo is not None:
        campo_data = (
            "DT_SIN_PRI" if consulta.filtros.periodo.base == "sintomas" else "DT_NOTIFIC"
        )
        tempo = Tempo(
            campo=campo_data,
            de=consulta.filtros.periodo.de,
            ate=consulta.filtros.periodo.ate,
        )

    dimensoes_spec: list[Dimensao] = [
        Dimensao(campo=d.value) for d in consulta.dimensoes
    ]

    return QuerySpec(
        escopo=consulta.escopo,
        medida=medida,
        dimensoes=dimensoes_spec,
        filtros=filtros_spec,
        idade=idade,
        tempo=tempo,
        ordenacao=consulta.ordenacao,
        limite=consulta.limite,
        proveniencia_intencao=ProvenienciaIntencao(via="adaptador_legado"),
    )


def executar_consulta_via_query_spec(
    consulta: Consulta | dict[str, Any],
    db_path: Path | str,
    *,
    suprimir_territorial: bool = True,
    hoje: dt.date | None = None,
    agora: dt.datetime | None = None,
) -> dict[str, Any]:
    """
    Executa a Consulta legada compilando-a internamente para QuerySpec e executando-a
    via executar_query_spec_local, devolvendo o dicionário no formato exato ResultadoConsulta.
    """
    if not isinstance(consulta, Consulta):
        consulta = Consulta.model_validate(consulta)

    prov = obter_proveniencia(db_path)
    agora = agora or dt.datetime.now(dt.timezone.utc)
    hoje = hoje or agora.date()

    spec = converter_consulta_para_query_spec(consulta)
    res_spec = executar_query_spec_local(
        spec,
        db_path,
        suprimir_territorial=suprimir_territorial,
        hoje=hoje,
        agora=agora,
    )

    def_metrica = CATALOGO_METRICAS[consulta.metrica.value]

    # Estruturação no formato canônico ResultadoConsulta v0.1
    resultado: dict[str, Any] = {
        "selo": res_spec["selo"],
        "contrato_versao": CONTRATO_VERSAO,
        "consulta": consulta.model_dump(mode="json"),
        "spec": res_spec["spec"],
        "query_spec": res_spec["query_spec"],
        "metrica": {
            "id": def_metrica.id,
            "rotulo": def_metrica.rotulo,
            "unidade": def_metrica.unidade,
            "tipo": def_metrica.tipo,
            "fonte_definicao": def_metrica.fonte_definicao,
            "rotulo_numerador": def_metrica.rotulo_numerador,
            "rotulo_denominador": def_metrica.rotulo_denominador,
        },
        "valor": res_spec["valor"],
        "numerador": None,
        "denominador": None,
        "serie": None,
        "motivo": res_spec.get("motivo"),
        "metadados": {
            "snapshot": Path(prov.caminho).name,
            "snapshot_sha256": prov.sha256,
            "snapshot_ate": prov.snapshot_ate,
            "snapshot_epi_ate": prov.snapshot_epi_ate,
            "snapshot_registros": prov.total_registros,
            "catalogo_versao": CATALOGO_VERSAO,
            "contrato_versao": CONTRATO_VERSAO,
            "gerado_em": agora.isoformat(),
        },
        "avisos": _avaliar_avisos_temporais(consulta, prov, hoje),
    }

    # Numerador e Denominador escalares (apenas quando não há dimensões)
    if not consulta.dimensoes:
        if res_spec.get("numerador") is not None:
            resultado["numerador"] = {
                "rotulo": def_metrica.rotulo_numerador,
                "valor": res_spec["numerador"]["valor"],
            }

        if def_metrica.tipo in {"taxa", "proporcao"}:
            den_val = (
                res_spec["denominador"]["valor"]
                if res_spec.get("denominador") is not None
                else 0
            )
            resultado["denominador"] = {
                "rotulo": def_metrica.rotulo_denominador,
                "valor": den_val,
            }
            if den_val == 0 or resultado["valor"] is None or resultado["motivo"] in ("denominador_zero", "zero_casos"):
                motivo = _motivo_denominador_zero(consulta.metrica)
                resultado["valor"] = None
                resultado["selo"] = "SEM_RESPOSTA"
                resultado["motivo"] = motivo
                resultado["avisos"].append({"codigo": "denominador_zero", "detalhe": motivo})
        else:
            resultado["denominador"] = None
    else:
        resultado["numerador"] = None
        resultado["denominador"] = None
        resultado["valor"] = None

    # Preservar avisos específicos de execução (k-anonimato, denominador pequeno, etc.)
    codigos_existentes = {a["codigo"] for a in resultado["avisos"]}
    for aviso in res_spec.get("avisos", []):
        if aviso["codigo"] not in codigos_existentes and aviso["codigo"] != "periodo_incompleto":
            resultado["avisos"].append(aviso)
            codigos_existentes.add(aviso["codigo"])

    # Série
    if res_spec.get("serie") is not None:
        dim_aliases = [d.value for d in consulta.dimensoes]
        serie_limpa: list[dict[str, Any]] = []
        for item in res_spec["serie"]:
            d_item = {d: item[d] for d in dim_aliases if d in item}
            d_item["valor"] = item.get("valor")
            serie_limpa.append(d_item)
        resultado["serie"] = serie_limpa

    # Selo final
    if resultado["selo"] != "SEM_RESPOSTA":
        if resultado["avisos"]:
            resultado["selo"] = "DADO_PARCIAL"
        else:
            resultado["selo"] = "DADO"

    return resultado


__all__ = [
    "converter_consulta_para_query_spec",
    "executar_consulta_via_query_spec",
]
