"""Auditoria de cobertura estrutural, aridade e balanceamento das partições v7 (K5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU
from .particoes_nlu_v7 import (
    ORIGENS_LEGADO_K5,
    PAPEIS,
    carregar_dados_estruturados,
    validar_corpus_v7,
    validar_particoes_v7,
)


def _checar_cotas_mapa(
    erros: list[str],
    papel: str,
    campo: str,
    observado: dict[str, int],
    esperado: dict[str, int],
) -> dict[str, dict[str, int]]:
    detalhes: dict[str, dict[str, int]] = {}
    for chave, alvo in esperado.items():
        chave_str = str(chave)
        atual = int(observado.get(chave_str, observado.get(chave, 0)))
        detalhes[chave_str] = {"observado": atual, "esperado": int(alvo)}
        if atual != int(alvo):
            erros.append(f"{papel}.{campo}[{chave_str}]={atual}, esperado {alvo}")
    return detalhes


def resumir_cobertura_v7(relatorio_particoes: dict[str, Any], desenho: dict[str, Any]) -> dict[str, Any]:
    """Compara distribuições observadas nas partições v7 com ``desenho_experimental.json``."""
    particoes_planejadas = desenho.get("particoes_planejadas")
    if not isinstance(particoes_planejadas, dict):
        raise ValueError("desenho experimental sem particoes_planejadas")

    distribuicoes = relatorio_particoes.get("distribuicoes")
    proveniencia = relatorio_particoes.get("proveniencia", {})
    if not isinstance(distribuicoes, dict):
        raise ValueError("relatório de partições sem distribuicoes")

    erros: list[str] = []
    por_papel: dict[str, dict[str, Any]] = {}

    for papel in PAPEIS:
        if papel not in distribuicoes:
            erros.append(f"partição ausente no relatório: {papel}")
            continue
        obs = distribuicoes[papel]
        spec = particoes_planejadas.get(papel, {})
        resumo_papel: dict[str, Any] = {"observado": obs, "verificacoes": {}}

        for campo in ("total", "representaveis", "globais"):
            if campo in spec:
                atual = int(obs.get(campo, 0))
                alvo = int(spec[campo])
                resumo_papel["verificacoes"][campo] = {"observado": atual, "esperado": alvo}
                if atual != alvo:
                    erros.append(f"{papel}.{campo}={atual}, esperado {alvo}")

        if isinstance(spec.get("por_decisao"), dict):
            resumo_papel["verificacoes"]["por_decisao"] = _checar_cotas_mapa(
                erros, papel, "por_decisao", obs.get("decisoes", {}), spec["por_decisao"],
            )

        for chave_comp in ("por_componentes_representaveis", "por_componentes"):
            if isinstance(spec.get(chave_comp), dict):
                obs_comp = obs.get("por_componentes_representaveis", obs.get("por_componentes", {}))
                resumo_papel["verificacoes"][chave_comp] = _checar_cotas_mapa(
                    erros, papel, chave_comp, obs_comp, spec[chave_comp],
                )

        topos = obs.get("topologias", {})
        if "min_convergentes" in spec:
            conv = int(topos.get("convergente", 0))
            alvo_conv = int(spec["min_convergentes"])
            resumo_papel["verificacoes"]["min_convergentes"] = {"observado": conv, "minimo": alvo_conv}
            if conv < alvo_conv:
                erros.append(f"{papel}.convergente={conv} abaixo de min_convergentes={alvo_conv}")

        if "min_divergentes" in spec:
            div = int(topos.get("divergente", 0))
            alvo_div = int(spec["min_divergentes"])
            resumo_papel["verificacoes"]["min_divergentes"] = {"observado": div, "minimo": alvo_div}
            if div < alvo_div:
                erros.append(f"{papel}.divergente={div} abaixo de min_divergentes={alvo_div}")

        if "max_proporcao_arestas_reversas" in spec:
            prop = float(obs.get("proporcao_arestas_reversas", 0.0))
            teto = float(spec["max_proporcao_arestas_reversas"])
            resumo_papel["verificacoes"]["max_proporcao_arestas_reversas"] = {"observado": prop, "maximo": teto}
            if prop > teto:
                erros.append(f"{papel}.proporcao_arestas_reversas={prop:.4f} acima de {teto:.4f}")

        info_prov = proveniencia.get(papel, {})
        origens_papel = info_prov.get("origens", {})
        legado_total = sum(origens_papel.get(o, 0) for o in ORIGENS_LEGADO_K5)
        resumo_papel["proveniencia"] = {
            "origens": origens_papel,
            "legado_total": legado_total,
            "legado_sem_raiz": int(info_prov.get("legado_sem_raiz", 0)),
            "raizes_identificadas": len(info_prov.get("raizes_unicas", [])),
            "templates_identificados": len(info_prov.get("templates_unicos", [])),
        }
        por_papel[papel] = resumo_papel

    return {
        "versao": desenho.get("versao", "2.0.0"),
        "atende_criterios": not erros,
        "erros": erros,
        "por_papel": por_papel,
    }


def validar_cobertura_v7(relatorio_particoes: dict[str, Any], desenho: dict[str, Any]) -> dict[str, Any]:
    """Levanta ``ValueError`` se qualquer cota ou invariante estrutural de cobertura falhar."""
    resumo = resumir_cobertura_v7(relatorio_particoes, desenho)
    if not resumo["atende_criterios"]:
        raise ValueError("; ".join(resumo["erros"]))
    return resumo


def auditar_cobertura_particoes_v7(
    base: Path,
    *,
    manifestos: dict[str, Path | tuple[Path, str]],
    proveniencias: Path | dict[str, Path] | dict[str, dict],
    desenho: Path | dict[str, Any],
) -> dict[str, Any]:
    """Carrega partições, proveniências e desenho experimental estritamente e audita a cobertura."""
    desenho_obj = desenho if isinstance(desenho, dict) else carregar_dados_estruturados(Path(desenho))
    relatorio = validar_particoes_v7(base, manifestos=manifestos, proveniencias=proveniencias)
    return validar_cobertura_v7(relatorio, desenho_obj)


def auditar_cobertura_corpus_v7(
    anotacoes_por_papel: dict[str, list[AnotacaoNLU]],
    *,
    proveniencias: dict[str, dict],
    desenho: dict[str, Any],
) -> dict[str, Any]:
    """Valida corpus em memória e audita cotas contra ``desenho``."""
    relatorio = validar_corpus_v7(anotacoes_por_papel, proveniencias=proveniencias)
    return validar_cobertura_v7(relatorio, desenho)
