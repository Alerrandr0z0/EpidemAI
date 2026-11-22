"""Auditoria de cobertura estrutural, aridade e balanceamento das partições v7 (K5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU
from .particoes_nlu_v7 import (
    DECISOES_K5,
    ORIGENS_LEGADO_K5,
    PAPEIS,
    carregar_dados_estruturados,
    validar_corpus_v7,
    validar_particoes_v7,
)
from .schema_desenho_v7 import calcular_cramers_v, derivar_tabela_viabilidade_3d


TOPOLOGIAS_PRINCIPAIS_V7 = ("unico", "independente", "linear", "convergente", "divergente", "misto")


def _checar_celulas_3d(
    erros: list[str],
    papel: str,
    celulas_3d: dict[str, int],
    tabela_viab: dict[int, tuple[str, ...]],
) -> dict[str, int]:
    invalidas: dict[str, int] = {}
    for chave, qtd in celulas_3d.items():
        if int(qtd) <= 0:
            continue
        partes = chave.split("|")
        if len(partes) != 3:
            erros.append(f"{papel}.celulas_3d chave inválida: {chave}")
            continue
        _dec, ar_s, topo = partes
        ar = int(ar_s)
        if ar not in tabela_viab or topo not in tabela_viab[ar]:
            invalidas[chave] = int(qtd)
            erros.append(f"{papel}.celulas_3d célula impossível {chave}={qtd}")
    return invalidas


def _checar_pisos_familias(
    erros: list[str],
    avisos: list[str],
    papel: str,
    obs: dict[str, Any],
    pisos_spec: dict[str, int],
) -> dict[str, Any]:
    fam_dec = obs.get("familias_por_decisao", {})
    fam_ar = obs.get("familias_por_aridade", {})
    fam_topo = obs.get("familias_por_topologia", {})
    piso_dec = int(pisos_spec.get("por_decisao", 0))
    piso_ar = int(pisos_spec.get("por_aridade", 0))
    for dec in DECISOES_K5:
        val = int(fam_dec.get(dec, 0))
        if val < piso_dec:
            erros.append(f"{papel}.familias_por_decisao[{dec}]={val} < {piso_dec}")
    for ar_s, val_ar in fam_ar.items():
        if int(val_ar) < piso_ar:
            erros.append(f"{papel}.familias_por_aridade[{ar_s}]={val_ar} < {piso_ar}")
    piso_topo = pisos_spec.get("por_topologia_principal")
    for topo in TOPOLOGIAS_PRINCIPAIS_V7:
        val_t = int(fam_topo.get(topo, 0))
        if piso_topo is not None and val_t < int(piso_topo):
            erros.append(f"{papel}.familias_por_topologia[{topo}]={val_t} < {piso_topo}")
        elif piso_topo is None and 0 < val_t < 30:
            avisos.append(f"aviso_amostra_pequena:{papel}.topologia[{topo}]={val_t} (<30 familias)")
    return {"por_decisao": fam_dec, "por_aridade": fam_ar, "por_topologia": fam_topo}


def _matriz_binom_por_decisao(mapa: dict[str, dict[str, int]]) -> np.ndarray:
    linhas = [[int(mapa.get(d, {}).get(col, 0)) for d in DECISOES_K5] for col in ("sem", "com")]
    return np.asarray(linhas, dtype=float)


def _matriz_origens_por_decisao(mapa: dict[str, dict[str, int]]) -> np.ndarray:
    if not mapa:
        return np.zeros((0, len(DECISOES_K5)), dtype=float)
    linhas = [[int(counts.get(d, 0)) for d in DECISOES_K5] for counts in mapa.values()]
    return np.asarray(linhas, dtype=float)


def _checar_cramers_v_superficie(
    erros: list[str],
    papel: str,
    contingencias: dict[str, Any],
    politica_superficie: dict[str, Any],
) -> dict[str, float]:
    teto = float(politica_superficie.get("cramers_v_max", 0.15))
    v_pre = calcular_cramers_v(_matriz_binom_por_decisao(contingencias.get("preambulo_x_decisao", {})))
    v_hist = calcular_cramers_v(_matriz_binom_por_decisao(contingencias.get("historico_x_decisao", {})))
    v_orig = calcular_cramers_v(_matriz_origens_por_decisao(contingencias.get("origem_dado_x_decisao", {})))
    resultados = {"preambulo": v_pre, "historico": v_hist, "origem_dado": v_orig}
    for chave in ("preambulo", "historico"):
        if resultados[chave] > teto:
            erros.append(f"{papel}.cramers_v[{chave}]={resultados[chave]:.4f} > {teto:.4f}")
    # Em treino, v6 K4 nao possui classe documental nativa, logo origem_dado e reportada como diagnostico
    if papel != "treino" and v_orig > teto:
        erros.append(f"{papel}.cramers_v[origem_dado]={v_orig:.4f} > {teto:.4f}")
    return resultados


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


def _auditar_extensoes_adr007(
    erros: list[str],
    avisos: list[str],
    papel: str,
    obs: dict[str, Any],
    desenho: dict[str, Any],
    resumo_papel: dict[str, Any],
    tabela_viab: dict[int, tuple[str, ...]],
) -> None:
    celulas_3d = obs.get("celulas_3d")
    if isinstance(celulas_3d, dict):
        resumo_papel["verificacoes"]["celulas_3d_invalidas"] = _checar_celulas_3d(erros, papel, celulas_3d, tabela_viab)
    pisos_mapa = desenho.get("pisos_familias_reportaveis")
    if isinstance(pisos_mapa, dict) and isinstance(pisos_mapa.get(papel), dict):
        resumo_papel["verificacoes"]["pisos_familias_reportaveis"] = _checar_pisos_familias(
            erros, avisos, papel, obs, pisos_mapa[papel],
        )
    pol_sup = desenho.get("politica_superficie")
    cont = obs.get("contingencias")
    if isinstance(pol_sup, dict) and isinstance(cont, dict):
        resumo_papel["verificacoes"]["cramers_v"] = _checar_cramers_v_superficie(erros, papel, cont, pol_sup)


def resumir_cobertura_v7(relatorio_particoes: dict[str, Any], desenho: dict[str, Any]) -> dict[str, Any]:
    """Compara distribuições observadas nas partições v7 com ``desenho_experimental.json``."""
    particoes_planejadas = desenho.get("particoes_planejadas")
    if not isinstance(particoes_planejadas, dict):
        raise ValueError("desenho experimental sem particoes_planejadas")

    distribuicoes = relatorio_particoes.get("distribuicoes")
    proveniencia = relatorio_particoes.get("proveniencia", {})
    if not isinstance(distribuicoes, dict):
        raise ValueError("relatório de partições sem distribuicoes")

    tabela_viab = derivar_tabela_viabilidade_3d()
    erros: list[str] = []
    avisos: list[str] = []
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

        _auditar_extensoes_adr007(erros, avisos, papel, obs, desenho, resumo_papel, tabela_viab)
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
        "avisos_amostra_pequena": avisos,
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
