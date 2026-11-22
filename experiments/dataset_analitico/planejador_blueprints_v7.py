"""Planejador determinístico de Blueprints enxutos, pares mínimos reais e cotas MILP (ADR-007 v1.1.6)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import date
import hashlib
import json
import random
from typing import Any

from .particoes_nlu_v7 import DECISOES_K5
from .recursos_blueprint_v7 import (
    AGRAVOS_CATALOGO,
    AGRAVOS_POR_NOME,
    DENSIDADES_SLOTS,
    ESTILOS_SUPERFICIE,
    MODOS_RELACAO_DISCURSO,
    AncoraDocumental,
    combinacao_executar_compativel,
    construir_perfil_realizacao,
    sortear_combinacao_slots,
    sortear_local_estratificado,
)
from .schema_desenho_v7 import derivar_tabela_viabilidade_3d
from .tempo_canonico_v7 import (
    ENVELOPES_TEMPORAIS_POR_PAPEL,
    PeriodoCanonico,
    sortear_periodo_canonico,
)

_FRONTEIRAS_PARES_MINIMOS: tuple[tuple[str, str], ...] = (
    ("executar", "documental"),
    ("executar", "clarificar"),
    ("fora_escopo", "nao_respondível"),
)


def _edges_linear(aridade: int) -> list[list[str]]:
    edges: list[list[str]] = [[]]
    for i in range(1, aridade):
        edges.append([f"c{i - 1}"])
    return edges


def _edges_convergente(aridade: int) -> list[list[str]]:
    edges = [[] for _ in range(aridade)]
    edges[aridade - 1] = [f"c{j}" for j in range(aridade - 1)]
    return edges


def _edges_divergente(aridade: int) -> list[list[str]]:
    edges = [[] for _ in range(aridade)]
    for i in range(1, aridade):
        edges[i] = ["c0"]
    return edges


def construir_arestas_padrao_dag(aridade: int, topologia: str) -> list[list[str]]:
    """Constroi lista de ``depende_de`` canônica garantidamente coerente com ``classificar_topologia_componentes``."""
    if aridade == 1 and topologia == "unico":
        return [[]]
    if aridade >= 2 and topologia == "independente":
        return [[] for _ in range(aridade)]
    if aridade >= 2 and topologia == "linear":
        return _edges_linear(aridade)
    if aridade >= 3 and topologia == "convergente":
        return _edges_convergente(aridade)
    if aridade >= 3 and topologia == "divergente":
        return _edges_divergente(aridade)
    if topologia == "misto" and aridade == 3:
        return [[], ["c0"], []]
    if topologia == "misto" and aridade == 4:
        return [[], ["c0"], ["c0"], ["c1", "c2"]]
    raise ValueError(f"combinação impossível (aridade={aridade}, topologia={topologia})")


def _aplicar_ordem_discurso(
    aridade: int,
    deps_lista: list[list[str]],
    eh_reversa: bool,
    rng: random.Random | None = None,
) -> list[int]:
    if not eh_reversa:
        return list(range(aridade))
    pares = [
        (int(dep[1:]), idx_filho)
        for idx_filho in range(aridade)
        for dep in deps_lista[idx_filho]
    ]
    if not pares:
        return list(range(aridade))
    _, idx_filho = rng.choice(pares) if rng is not None else pares[0]
    ordens = [0] * aridade
    ordem_atual = 1
    for k in range(aridade):
        if k != idx_filho:
            ordens[k] = ordem_atual
            ordem_atual += 1
    return ordens


@dataclass
class BlueprintComponenteV7:
    """Plano abstrato para um componente do exemplo antes da realização textual."""

    id: str
    decisao: str
    depende_de: list[str]
    ordem_discurso: int
    tem_anafora: bool
    slots: dict[str, Any] = field(default_factory=dict)


@dataclass
class BlueprintExemploV7:
    """Contrato completo de realização de um exemplo NLU v7."""

    blueprint_id: str
    papel: str
    familia_id: str
    raiz_id: str
    template_id: str
    cenario_canonico_id: str
    decisao_indice: str
    aridade: int
    topologia: str
    estilo: str
    canal: str
    densidade_slots: str
    data_referencia: str
    tem_preambulo: bool
    tem_historico: bool
    modo_relacao: str | None
    eh_ordem_reversa: bool
    par_minimo_id: str | None
    origem_dado: str
    componentes: list[BlueprintComponenteV7]

    def para_dict(self) -> dict[str, Any]:
        return {
            "blueprint_id": self.blueprint_id,
            "papel": self.papel,
            "familia_id": self.familia_id,
            "raiz_id": self.raiz_id,
            "template_id": self.template_id,
            "cenario_canonico_id": self.cenario_canonico_id,
            "decisao_indice": self.decisao_indice,
            "aridade": self.aridade,
            "topologia": self.topologia,
            "estilo": self.estilo,
            "canal": self.canal,
            "densidade_slots": self.densidade_slots,
            "data_referencia": self.data_referencia,
            "tem_preambulo": self.tem_preambulo,
            "tem_historico": self.tem_historico,
            "modo_relacao": self.modo_relacao,
            "eh_ordem_reversa": self.eh_ordem_reversa,
            "par_minimo_id": self.par_minimo_id,
            "origem_dado": self.origem_dado,
            "componentes": [
                {
                    "id": c.id,
                    "decisao": c.decisao,
                    "depende_de": list(c.depende_de),
                    "ordem_discurso": c.ordem_discurso,
                    "tem_anafora": c.tem_anafora,
                    "slots": copy.deepcopy(c.slots),
                }
                for c in self.componentes
            ],
        }

    def spec_hash(self) -> str:
        """Retorna SHA-256 canônico da especificação completa para versionamento de cache."""
        canon = json.dumps(self.para_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _ReservaParMinimo:
    par_id: str
    familia_id: str
    aridade: int
    topologia: str
    estilo: str
    canal: str
    densidade: str
    tem_preambulo: bool
    eh_reversa: bool
    modo_relacao: str | None
    agravo: str
    metrica: str
    local: str
    periodo_canonico: PeriodoCanonico
    decisoes_filhos: tuple[str, ...]
    seed_filhos: str
    cursor_manual_filhos: int


def _escolher_decisao_filho(_decisao_pai: str, rng: random.Random) -> str:
    return rng.choice(DECISOES_K5)


def _resolver_superficie_e_modo(
    *,
    papel: str,
    seq_idx: int,
    prefixo_id: str,
    aridade: int,
    deps_lista: list[list[str]],
    estilo: str,
    tem_preambulo: bool,
    par_reserva: _ReservaParMinimo | None,
    taxa_arestas_reversas: float,
    contador_modo: dict[bool, int] | None,
    rng: random.Random,
) -> tuple[str, str, str, bool, bool, bool, str | None]:
    if par_reserva is not None:
        return (
            par_reserva.estilo,
            par_reserva.canal,
            par_reserva.densidade,
            par_reserva.tem_preambulo,
            par_reserva.estilo == "indireto_eliptico_historico",
            par_reserva.eh_reversa,
            par_reserva.modo_relacao,
        )
    densidade = "eliptica_historico" if estilo == "indireto_eliptico_historico" else rng.choice(DENSIDADES_SLOTS[:3])
    perfil_real = construir_perfil_realizacao(
        estilo, densidade, seed_chave=f"{prefixo_id}|{papel}|{seq_idx}", tem_preambulo=tem_preambulo,
    )
    dependente = any(deps_lista)
    eh_reversa = bool(aridade >= 2 and dependente and rng.random() < taxa_arestas_reversas)
    if aridade == 1:
        modo_relacao = None
    elif contador_modo is not None:
        idx_m = contador_modo[dependente]
        contador_modo[dependente] = idx_m + 1
        modo_relacao = MODOS_RELACAO_DISCURSO[idx_m % len(MODOS_RELACAO_DISCURSO)]
    else:
        modo_relacao = rng.choice(MODOS_RELACAO_DISCURSO)
    return (
        perfil_real.estilo,
        perfil_real.canal,
        perfil_real.densidade,
        perfil_real.tem_preambulo,
        perfil_real.tem_historico,
        eh_reversa,
        modo_relacao,
    )


def _periodo_canonico_de_dict(bruto: dict[str, str] | None) -> PeriodoCanonico | None:
    if not isinstance(bruto, dict):
        return None
    return PeriodoCanonico(
        inicio=date.fromisoformat(str(bruto["inicio"])),
        fim=date.fromisoformat(str(bruto["fim"])),
        formato=str(bruto["formato"]),
        texto=str(bruto["texto"]),
        data_referencia=date.fromisoformat(str(bruto["data_referencia"])),
    )


def _herdar_de_pais(
    deps_comp: list[str],
    comps: list[BlueprintComponenteV7],
) -> tuple[str | None, str | None, str | None, PeriodoCanonico | None, set[str]]:
    agr: str | None = None
    loc: str | None = None
    per: str | None = None
    per_can: PeriodoCanonico | None = None
    for dep in deps_comp:
        pai_idx = int(dep[1:])
        slots_pai = comps[pai_idx].slots
        agr = agr or slots_pai.get("agravo")
        loc = loc or slots_pai.get("local")
        per = per or slots_pai.get("periodo")
        per_can = per_can or _periodo_canonico_de_dict(slots_pai.get("periodo_canonico"))
    herdados = {k for k, v in (("agravo", agr), ("local", loc), ("periodo", per)) if v is not None}
    return agr, loc, per, per_can, herdados


def _resolver_heranca_slots(
    idx_comp: int,
    *,
    ordens: list[int],
    deps_lista: list[list[str]],
    comps: list[BlueprintComponenteV7],
    par_reserva: _ReservaParMinimo | None,
    agravo_forcado: str | None,
    local_forcado: str | None,
    periodo_forcado: str | None,
    periodo_canonico_forcado: PeriodoCanonico | None,
) -> tuple[str | None, str | None, str | None, PeriodoCanonico | None, set[str]]:
    if par_reserva is not None:
        herdados = {"agravo", "local", "periodo"} if deps_lista[idx_comp] else set()
        return (
            par_reserva.agravo,
            par_reserva.local,
            par_reserva.periodo_canonico.texto,
            par_reserva.periodo_canonico,
            herdados,
        )
    if deps_lista[idx_comp]:
        agr, loc, per, per_can, herdados = _herdar_de_pais(deps_lista[idx_comp], comps)
        return (
            agr or agravo_forcado,
            loc or local_forcado,
            per or periodo_forcado,
            per_can or periodo_canonico_forcado,
            herdados,
        )
    if ordens[idx_comp] == 0:
        return agravo_forcado, local_forcado, periodo_forcado, periodo_canonico_forcado, set()
    eh_pai_reverso = any(f"c{idx_comp}" in deps_lista[k] and ordens[k] == 0 for k in range(len(deps_lista)))
    if eh_pai_reverso:
        return agravo_forcado, local_forcado, periodo_forcado, periodo_canonico_forcado, set()
    return None, None, None, None, set()


def _materializar_componente_blueprint(
    i: int,
    *,
    papel: str,
    dec_comp: str,
    densidade: str,
    ordens: list[int],
    deps_lista: list[list[str]],
    nos_pais: set[str],
    comps: list[BlueprintComponenteV7],
    par_reserva: _ReservaParMinimo | None,
    rng: random.Random,
    ancoras_manuais: list[AncoraDocumental],
    cursor_manual: int,
    ano_referencia: int | None,
    agravo_forcado: str | None,
    local_forcado: str | None,
    periodo_forcado: str | None,
    periodo_canonico_forcado: PeriodoCanonico | None,
    ancoras_usadas: set[str],
    motivos_ood_usados: set[str],
) -> tuple[BlueprintComponenteV7, int]:
    cid = f"c{i}"
    agr_i, loc_i, per_i, per_can_i, slots_herdados = _resolver_heranca_slots(
        i,
        ordens=ordens,
        deps_lista=deps_lista,
        comps=comps,
        par_reserva=par_reserva,
        agravo_forcado=agravo_forcado,
        local_forcado=local_forcado,
        periodo_forcado=periodo_forcado,
        periodo_canonico_forcado=periodo_canonico_forcado,
    )
    bloqueados_clar = set(slots_herdados)
    if cid in nos_pais:
        bloqueados_clar.add("agravo")
    eh_indice = ordens[i] == 0
    fixar_fundo = par_reserva is not None and not eh_indice
    rng_comp = random.Random(f"{par_reserva.seed_filhos}|{cid}") if (par_reserva and fixar_fundo) else rng
    cur_comp = (par_reserva.cursor_manual_filhos + i) if (par_reserva and fixar_fundo) else cursor_manual
    slots, novo_cursor = sortear_combinacao_slots(
        papel=papel,
        decisao=dec_comp,
        densidade=densidade,
        rng=rng_comp,
        ancoras_manuais=ancoras_manuais,
        cursor_manual=cur_comp,
        ano_referencia=ano_referencia,
        agravo_forcado=agr_i,
        local_forcado=loc_i,
        periodo_forcado=per_i,
        periodo_canonico_forcado=per_can_i,
        metrica_forcada=par_reserva.metrica if (par_reserva and eh_indice) else None,
        no_conectado_dag=bool(deps_lista[i]) or (cid in nos_pais),
        slots_bloqueados_clarificar=bloqueados_clar or None,
        ancoras_excluidas=ancoras_usadas or None,
        motivos_ood_excluidos=(motivos_ood_usados or None) if par_reserva is None else None,
    )
    if "ancora_manual" in slots:
        ancoras_usadas.add(str(slots["ancora_manual"]["ancora_id"]))
    cod_ood = slots.get("motivo_impossivel") or slots.get("motivo_fora_escopo")
    if cod_ood:
        motivos_ood_usados.add(str(cod_ood))
    comp = BlueprintComponenteV7(
        id=cid,
        decisao=dec_comp,
        depende_de=deps_lista[i],
        ordem_discurso=ordens[i],
        tem_anafora=bool(deps_lista[i]),
        slots=slots,
    )
    return comp, (cursor_manual if fixar_fundo else novo_cursor)


def _montar_blueprint_unico(
    *,
    papel: str,
    seq_idx: int,
    decisao_idx: str,
    aridade: int,
    topologia: str,
    estilo: str,
    tem_preambulo: bool,
    par_minimo_id: str | None,
    familia_id: str,
    origem_dado: str,
    rng: random.Random,
    ancoras_manuais: list[AncoraDocumental],
    cursor_manual: int,
    ano_referencia: int | None = None,
    agravo_forcado: str | None = None,
    local_forcado: str | None = None,
    periodo_forcado: str | None = None,
    periodo_canonico_forcado: PeriodoCanonico | None = None,
    par_reserva: _ReservaParMinimo | None = None,
    prefixo_id: str = "bp",
    prefixo_raiz: str = "raiz",
    taxa_arestas_reversas: float = 0.08,
    contador_modo: dict[bool, int] | None = None,
) -> tuple[BlueprintExemploV7, int]:
    deps_lista = construir_arestas_padrao_dag(aridade, topologia)
    est, canal, densidade, tem_pre, tem_hist, eh_rev, modo_rel = _resolver_superficie_e_modo(
        papel=papel,
        seq_idx=seq_idx,
        prefixo_id=prefixo_id,
        aridade=aridade,
        deps_lista=deps_lista,
        estilo=estilo,
        tem_preambulo=tem_preambulo,
        par_reserva=par_reserva,
        taxa_arestas_reversas=taxa_arestas_reversas,
        contador_modo=contador_modo,
        rng=rng,
    )
    ordens = _aplicar_ordem_discurso(aridade, deps_lista, eh_rev, rng=(None if par_reserva is not None else rng))
    data_ref_iso = ENVELOPES_TEMPORAIS_POR_PAPEL[papel].data_referencia.isoformat()

    nos_pais = {dep for deps in deps_lista for dep in deps}
    ancoras_usadas: set[str] = set()
    motivos_ood_usados: set[str] = set()
    comps: list[BlueprintComponenteV7] = []
    pos_filho_par = 0
    for i in range(aridade):
        if ordens[i] == 0:
            dec_comp = decisao_idx
        elif par_reserva is not None and pos_filho_par < len(par_reserva.decisoes_filhos):
            dec_comp = par_reserva.decisoes_filhos[pos_filho_par]
            pos_filho_par += 1
        else:
            dec_comp = _escolher_decisao_filho(decisao_idx, rng)

        comp, cursor_manual = _materializar_componente_blueprint(
            i,
            papel=papel,
            dec_comp=dec_comp,
            densidade=densidade,
            ordens=ordens,
            deps_lista=deps_lista,
            nos_pais=nos_pais,
            comps=comps,
            par_reserva=par_reserva,
            rng=rng,
            ancoras_manuais=ancoras_manuais,
            cursor_manual=cursor_manual,
            ano_referencia=ano_referencia,
            agravo_forcado=agravo_forcado,
            local_forcado=local_forcado,
            periodo_forcado=periodo_forcado,
            periodo_canonico_forcado=periodo_canonico_forcado,
            ancoras_usadas=ancoras_usadas,
            motivos_ood_usados=motivos_ood_usados,
        )
        comps.append(comp)

    ordenados = sorted(comps, key=lambda c: c.ordem_discurso)
    cenario_id = f"{topologia}|" + "+".join(
        str(c.slots.get("cenario_canonico_id", c.decisao)) for c in ordenados
    )
    return (
        BlueprintExemploV7(
            blueprint_id=f"{prefixo_id}_{papel}_{seq_idx:05d}",
            papel=papel,
            familia_id=familia_id,
            raiz_id=f"{prefixo_raiz}_{papel}_{seq_idx:05d}",
            template_id=f"tpl_{papel}_{topologia}_{est}_{seq_idx % 12:02d}",
            cenario_canonico_id=cenario_id,
            decisao_indice=decisao_idx,
            aridade=aridade,
            topologia=topologia,
            estilo=est,
            canal=canal,
            densidade_slots=densidade,
            data_referencia=data_ref_iso,
            tem_preambulo=tem_pre,
            tem_historico=tem_hist,
            modo_relacao=modo_rel,
            eh_ordem_reversa=eh_rev,
            par_minimo_id=par_minimo_id,
            origem_dado=origem_dado,
            componentes=comps,
        ),
        cursor_manual,
    )


def _chaves_estruturais_ordenadas(tarefas: list[tuple[str, int, str]]) -> list[tuple[int, str]]:
    preferencia = [(1, "unico"), (2, "independente"), (2, "linear")]
    existentes = {(ar, top) for _d, ar, top in tarefas}
    ordenadas = [c for c in preferencia if c in existentes]
    restantes = sorted(existentes - set(ordenadas))
    return ordenadas + restantes


def _construir_reserva_par(
    *,
    contador: int,
    papel: str,
    ar: int,
    top: str,
    dec_a: str,
    dec_b: str,
    agravos_doc_disp: list[str],
    taxa_arestas_reversas: float,
    rng: random.Random,
) -> _ReservaParMinimo:
    deps = construir_arestas_padrao_dag(ar, top)
    est = ESTILOS_SUPERFICIE[contador % len(ESTILOS_SUPERFICIE)]
    dens = "eliptica_historico" if est == "indireto_eliptico_historico" else rng.choice(DENSIDADES_SLOTS[:3])
    tem_pre = (contador % 7 == 0) and (est != "telegrafico_chat")
    perfil = construir_perfil_realizacao(
        est, dens, seed_chave=f"pm|{papel}|{contador}", tem_preambulo=tem_pre,
    )
    eh_rev = bool(ar >= 2 and any(deps) and rng.random() < taxa_arestas_reversas)
    modo_rel = None if ar == 1 else MODOS_RELACAO_DISCURSO[contador % len(MODOS_RELACAO_DISCURSO)]

    agravos_pool = agravos_doc_disp if "documental" in (dec_a, dec_b) else AGRAVOS_CATALOGO
    agravo_par = agravos_pool[contador % len(agravos_pool)]
    loc_obj = sortear_local_estratificado(papel, rng)
    gran_ef = loc_obj.granularidade if dens != "minima" else None
    perfil_ag = AGRAVOS_POR_NOME[agravo_par]
    mets_compat = [
        m for m in perfil_ag.metricas_compativeis
        if combinacao_executar_compativel(agravo_par, m, granularidade_local=gran_ef)[0]
    ] or list(perfil_ag.metricas_compativeis)
    metrica_par = rng.choice(mets_compat)
    filhos = tuple(_escolher_decisao_filho(dec_a, rng) for _ in range(max(0, ar - 1)))
    return _ReservaParMinimo(
        par_id=f"pm_{papel}_{contador:04d}",
        familia_id=f"fam_pm_{papel}_{contador:04d}",
        aridade=ar,
        topologia=top,
        estilo=est,
        canal=perfil.canal,
        densidade=dens,
        tem_preambulo=tem_pre,
        eh_reversa=eh_rev,
        modo_relacao=modo_rel,
        agravo=agravo_par,
        metrica=metrica_par,
        local=loc_obj.nome,
        periodo_canonico=sortear_periodo_canonico(papel, rng),
        decisoes_filhos=filhos,
        seed_filhos=f"pm_filhos|{papel}|{contador}",
        cursor_manual_filhos=contador * 17,
    )


def _planejar_pares_minimos_cruzados(
    tarefas: list[tuple[str, int, str]],
    *,
    papel: str,
    taxa_pares_minimos: float,
    ancoras_manuais: list[AncoraDocumental],
    taxa_arestas_reversas: float,
    rng: random.Random,
) -> tuple[dict[int, _ReservaParMinimo], list[tuple[int, int]]]:
    """Reserva pares mínimos completos na mesma ``(aridade, topologia)`` nas 3 fronteiras críticas."""
    por_celula: dict[tuple[str, int, str], list[int]] = {}
    for idx, chave in enumerate(tarefas):
        por_celula.setdefault(chave, []).append(idx)

    agravos_doc_disp = [
        ag for ag in AGRAVOS_CATALOGO if any(ag in a.agravos_compativeis for a in ancoras_manuais)
    ] or list(AGRAVOS_CATALOGO)
    combos_ord = _chaves_estruturais_ordenadas(tarefas)
    n_pares_total = max(3, int((len(tarefas) * taxa_pares_minimos) // 2))
    teto_por_fronteira = max(1, (n_pares_total + 2) // len(_FRONTEIRAS_PARES_MINIMOS))

    reservados: dict[int, _ReservaParMinimo] = {}
    pares_indices: list[tuple[int, int]] = []
    contador = 0
    for dec_a, dec_b in _FRONTEIRAS_PARES_MINIMOS:
        criados_f = 0
        for ar, top in combos_ord:
            lista_a = [i for i in por_celula.get((dec_a, ar, top), []) if i not in reservados]
            lista_b = [i for i in por_celula.get((dec_b, ar, top), []) if i not in reservados]
            for idx_a, idx_b in zip(lista_a, lista_b, strict=False):
                if criados_f >= teto_por_fronteira:
                    break
                info = _construir_reserva_par(
                    contador=contador,
                    papel=papel,
                    ar=ar,
                    top=top,
                    dec_a=dec_a,
                    dec_b=dec_b,
                    agravos_doc_disp=agravos_doc_disp,
                    taxa_arestas_reversas=taxa_arestas_reversas,
                    rng=rng,
                )
                reservados[idx_a] = info
                reservados[idx_b] = info
                pares_indices.append((idx_a, idx_b))
                contador += 1
                criados_f += 1
            if criados_f >= teto_por_fronteira:
                break
    return reservados, pares_indices


def gerar_blueprints_de_plano(
    *,
    papel: str,
    plano_papel: dict[str, Any],
    ancoras_manuais: list[AncoraDocumental],
    taxa_pares_minimos: float = 0.20,
    taxa_arestas_reversas: float = 0.08,
    ano_referencia: int | None = None,
    seed: int = 20261121,
) -> list[BlueprintExemploV7]:
    """Materializa blueprints de síntese a partir do plano testemunha MILP, mantendo pares adjacentes."""
    rng = random.Random(f"{seed}|{papel}")
    tarefas: list[tuple[str, int, str]] = []
    for aloc in plano_papel["alocacoes"]:
        qtd_sin = int(aloc["v7_sintese"])
        for _ in range(qtd_sin):
            tarefas.append((str(aloc["decisao"]), int(aloc["aridade"]), str(aloc["topologia"])))

    rng.shuffle(tarefas)
    cursor_manual = 0
    contador_estilo_dec: dict[str, int] = {d: 0 for d in DECISOES_K5}
    contador_modo: dict[bool, int] = {False: 0, True: 0}
    pares_reservados, pares_lista = _planejar_pares_minimos_cruzados(
        tarefas,
        papel=papel,
        taxa_pares_minimos=taxa_pares_minimos,
        ancoras_manuais=ancoras_manuais,
        taxa_arestas_reversas=taxa_arestas_reversas,
        rng=rng,
    )

    ordem_emissao: list[int] = [i for a, b in pares_lista for i in (a, b)]
    ordem_emissao.extend(i for i in range(len(tarefas)) if i not in pares_reservados)

    blueprints: list[BlueprintExemploV7] = []
    for seq_idx, idx_tarefa in enumerate(ordem_emissao):
        dec, aridade, topo = tarefas[idx_tarefa]
        par_info = pares_reservados.get(idx_tarefa)
        if par_info is not None:
            estilo = par_info.estilo
            tem_preambulo = par_info.tem_preambulo
            par_id, fam_id = par_info.par_id, par_info.familia_id
            origem_dado = "v7_par_minimo"
        else:
            ordem_est = contador_estilo_dec[dec]
            contador_estilo_dec[dec] += 1
            estilo = ESTILOS_SUPERFICIE[ordem_est % len(ESTILOS_SUPERFICIE)]
            tem_preambulo = (ordem_est % 7 == 0) and (estilo != "telegrafico_chat")
            par_id = None
            fam_id = f"fam_{papel}_{seq_idx:05d}"
            origem_dado = "v7_sintese_manual"

        bp, cursor_manual = _montar_blueprint_unico(
            papel=papel,
            seq_idx=seq_idx,
            decisao_idx=dec,
            aridade=aridade,
            topologia=topo,
            estilo=estilo,
            tem_preambulo=tem_preambulo,
            par_minimo_id=par_id,
            familia_id=fam_id,
            origem_dado=origem_dado,
            rng=rng,
            ancoras_manuais=ancoras_manuais,
            cursor_manual=cursor_manual,
            ano_referencia=ano_referencia,
            par_reserva=par_info,
            taxa_arestas_reversas=taxa_arestas_reversas,
            contador_modo=contador_modo,
        )
        blueprints.append(bp)

    return blueprints


def _tarefas_auxiliares(
    *,
    quantidade: int,
    plano_papel: dict[str, Any] | None,
    fator_escala: float,
    rng: random.Random,
) -> list[tuple[str, int, str]]:
    if plano_papel is not None:
        tarefas: list[tuple[str, int, str]] = []
        for aloc in plano_papel["alocacoes"]:
            qtd = int(aloc["v7_sintese"])
            if qtd <= 0:
                continue
            n_esc = max(1, int(round(qtd * fator_escala)))
            for _ in range(n_esc):
                tarefas.append((str(aloc["decisao"]), int(aloc["aridade"]), str(aloc["topologia"])))
        rng.shuffle(tarefas)
        return tarefas[:quantidade] if quantidade > 0 else tarefas

    viabilidade = derivar_tabela_viabilidade_3d()
    combos = [(ar, top) for ar, topos in sorted(viabilidade.items()) for top in topos]
    saida: list[tuple[str, int, str]] = []
    n_base = max(quantidade, len(DECISOES_K5) * len(combos))
    for idx in range(n_base):
        dec = DECISOES_K5[idx % len(DECISOES_K5)]
        ar, top = combos[(idx // len(DECISOES_K5)) % len(combos)]
        saida.append((dec, ar, top))
    if quantidade >= len(DECISOES_K5) * len(combos):
        return saida[:quantidade]
    rng.shuffle(saida)
    return saida[:quantidade]


def gerar_blueprints_auxiliares(
    *,
    papel: str,
    quantidade: int,
    ancoras_manuais: list[AncoraDocumental],
    plano_papel: dict[str, Any] | None = None,
    fator_escala: float = 0.25,
    taxa_arestas_reversas: float = 0.08,
    ano_referencia: int | None = None,
    seed: int = 20261121,
) -> list[BlueprintExemploV7]:
    """Gera blueprints auxiliares com IDs isolados (``bpaux_``), embaralhando antes de truncar."""
    rng = random.Random(f"{seed}|aux|{papel}")
    tarefas = _tarefas_auxiliares(
        quantidade=quantidade, plano_papel=plano_papel, fator_escala=fator_escala, rng=rng,
    )
    cursor_manual = 0
    contador_modo: dict[bool, int] = {False: 0, True: 0}
    saida: list[BlueprintExemploV7] = []
    for idx, (dec, aridade, topo) in enumerate(tarefas):
        estilo = ESTILOS_SUPERFICIE[idx % len(ESTILOS_SUPERFICIE)]
        tem_preambulo = (idx % 7 == 0) and (estilo != "telegrafico_chat")
        bp, cursor_manual = _montar_blueprint_unico(
            papel=papel,
            seq_idx=idx,
            decisao_idx=dec,
            aridade=aridade,
            topologia=topo,
            estilo=estilo,
            tem_preambulo=tem_preambulo,
            par_minimo_id=None,
            familia_id=f"fam_aux_{papel}_{idx:05d}",
            origem_dado="v7_auxiliar",
            rng=rng,
            ancoras_manuais=ancoras_manuais,
            cursor_manual=cursor_manual,
            ano_referencia=ano_referencia,
            prefixo_id="bpaux",
            prefixo_raiz="raiz_aux",
            taxa_arestas_reversas=taxa_arestas_reversas,
            contador_modo=contador_modo,
        )
        saida.append(bp)
    return saida
