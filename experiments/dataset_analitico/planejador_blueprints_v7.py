"""Planejador determinístico de Blueprints enxutos, pares mínimos e cotas MILP (ADR-007 v1.1.6)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from .particoes_nlu_v7 import DECISOES_K5
from .recursos_blueprint_v7 import (
    AGRAVOS_CATALOGO,
    CONECTIVOS_EXPLICITOS,
    CONECTIVOS_NEUTROS,
    DENSIDADES_SLOTS,
    ESTILOS_SUPERFICIE,
    AncoraDocumental,
    sortear_combinacao_slots,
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
    decisao_indice: str
    aridade: int
    topologia: str
    estilo: str
    densidade_slots: str
    tem_preambulo: bool
    tem_historico: bool
    tipo_conectivo: str
    conectivo_sugerido: str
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
            "decisao_indice": self.decisao_indice,
            "aridade": self.aridade,
            "topologia": self.topologia,
            "estilo": self.estilo,
            "densidade_slots": self.densidade_slots,
            "tem_preambulo": self.tem_preambulo,
            "tem_historico": self.tem_historico,
            "tipo_conectivo": self.tipo_conectivo,
            "conectivo_sugerido": self.conectivo_sugerido,
            "eh_ordem_reversa": self.eh_ordem_reversa,
            "par_minimo_id": self.par_minimo_id,
            "origem_dado": self.origem_dado,
            "componentes": [
                {
                    "id": c.id,
                    "decisao": c.decisao,
                    "depende_de": c.depende_de,
                    "ordem_discurso": c.ordem_discurso,
                    "tem_anafora": c.tem_anafora,
                    "slots": c.slots,
                }
                for c in self.componentes
            ],
        }


def _escolher_decisao_filho(decisao_pai: str, rng: random.Random) -> str:
    # Matriz de transicao aberta: ~45% mesma decisao, ~55% transicoes variadas entre todas as 5 classes
    if rng.random() < 0.45:
        return decisao_pai
    outras = [d for d in DECISOES_K5 if d != decisao_pai]
    return rng.choice(outras)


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
    ano_referencia: int = 2026,
    agravo_forcado: str | None = None,
) -> tuple[BlueprintExemploV7, int]:
    deps_lista = construir_arestas_padrao_dag(aridade, topologia)
    densidade = "eliptica_historico" if estilo == "indireto_eliptico_historico" else rng.choice(DENSIDADES_SLOTS[:3])
    eh_reversa = bool(aridade >= 2 and any(deps_lista) and rng.random() < 0.08)

    ordens = list(range(aridade))
    if eh_reversa:
        # Coloca um filho conectado antes do pai no discurso para exercitar aresta reversa controlada
        ordens[0], ordens[1] = ordens[1], ordens[0]

    eh_neutro = rng.random() < 0.65
    conectivo = rng.choice(CONECTIVOS_NEUTROS) if eh_neutro else rng.choice(CONECTIVOS_EXPLICITOS)

    comps: list[BlueprintComponenteV7] = []
    for i in range(aridade):
        dec_comp = decisao_idx if i == 0 else _escolher_decisao_filho(decisao_idx, rng)
        slots, cursor_manual = sortear_combinacao_slots(
            papel=papel,
            decisao=dec_comp,
            densidade=densidade,
            rng=rng,
            ancoras_manuais=ancoras_manuais,
            cursor_manual=cursor_manual,
            ano_referencia=ano_referencia,
            agravo_forcado=(agravo_forcado if i == 0 else None),
        )
        comps.append(
            BlueprintComponenteV7(
                id=f"c{i}",
                decisao=dec_comp,
                depende_de=deps_lista[i],
                ordem_discurso=ordens[i],
                tem_anafora=bool(deps_lista[i]),
                slots=slots,
            ),
        )

    return (
        BlueprintExemploV7(
            blueprint_id=f"bp_{papel}_{seq_idx:05d}",
            papel=papel,
            familia_id=familia_id,
            raiz_id=f"raiz_{papel}_{seq_idx:05d}",
            template_id=f"tpl_{papel}_{topologia}_{estilo}_{seq_idx % 12:02d}",
            decisao_indice=decisao_idx,
            aridade=aridade,
            topologia=topologia,
            estilo=estilo,
            densidade_slots=densidade,
            tem_preambulo=tem_preambulo,
            tem_historico=(estilo == "indireto_eliptico_historico"),
            tipo_conectivo="neutro" if eh_neutro else "explicito",
            conectivo_sugerido=conectivo,
            eh_ordem_reversa=eh_reversa,
            par_minimo_id=par_minimo_id,
            origem_dado=origem_dado,
            componentes=comps,
        ),
        cursor_manual,
    )


def _planejar_pares_minimos_cruzados(
    tarefas: list[tuple[str, int, str]],
    *,
    papel: str,
    taxa_pares_minimos: float,
    ancoras_manuais: list[AncoraDocumental],
) -> dict[int, tuple[str, str, str]]:
    """Reserva índices para contrastes mínimos contrafactuais com agravo compatível compartilhado."""
    n_pares_alvo = max(2, int((len(tarefas) * taxa_pares_minimos) // 2))
    por_dec_indices: dict[str, list[int]] = {d: [] for d in DECISOES_K5}
    for idx, (dec, _ar, _top) in enumerate(tarefas):
        por_dec_indices[dec].append(idx)

    agravos_doc_disp = [
        ag for ag in AGRAVOS_CATALOGO if any(ag in a.agravos_compativeis for a in ancoras_manuais)
    ] or list(AGRAVOS_CATALOGO)

    reservados: dict[int, tuple[str, str, str]] = {}
    contador = 0
    pares_exec_doc = min(
        n_pares_alvo,
        len(por_dec_indices.get("executar", [])),
        len(por_dec_indices.get("documental", [])),
    )
    for k in range(pares_exec_doc):
        par_id = f"pm_{papel}_{contador:04d}"
        fam_par = f"fam_pm_{papel}_{contador:04d}"
        agravo_par = agravos_doc_disp[k % len(agravos_doc_disp)]
        contador += 1
        reservados[por_dec_indices["executar"][k]] = (par_id, fam_par, agravo_par)
        reservados[por_dec_indices["documental"][k]] = (par_id, fam_par, agravo_par)

    pares_exec_cl = min(
        max(1, n_pares_alvo // 2),
        max(0, len(por_dec_indices.get("clarificar", [])) - 1),
        max(0, len(por_dec_indices.get("executar", [])) - pares_exec_doc),
    )
    for k in range(pares_exec_cl):
        par_id = f"pm_{papel}_{contador:04d}"
        fam_par = f"fam_pm_{papel}_{contador:04d}"
        agravo_par = AGRAVOS_CATALOGO[k % len(AGRAVOS_CATALOGO)]
        contador += 1
        reservados[por_dec_indices["executar"][pares_exec_doc + k]] = (par_id, fam_par, agravo_par)
        reservados[por_dec_indices["clarificar"][k]] = (par_id, fam_par, agravo_par)
    return reservados


def gerar_blueprints_de_plano(
    *,
    papel: str,
    plano_papel: dict[str, Any],
    ancoras_manuais: list[AncoraDocumental],
    taxa_pares_minimos: float = 0.20,
    ano_referencia: int = 2026,
    seed: int = 20261121,
) -> list[BlueprintExemploV7]:
    """Materializa blueprints de síntese a partir do plano testemunha MILP, balanceando estilo/superfície."""
    rng = random.Random(f"{seed}|{papel}")
    tarefas: list[tuple[str, int, str]] = []
    for aloc in plano_papel["alocacoes"]:
        qtd_sin = int(aloc["v7_sintese"])
        for _ in range(qtd_sin):
            tarefas.append((str(aloc["decisao"]), int(aloc["aridade"]), str(aloc["topologia"])))

    rng.shuffle(tarefas)
    cursor_manual = 0
    blueprints: list[BlueprintExemploV7] = []
    contador_estilo_dec: dict[str, int] = {d: 0 for d in DECISOES_K5}
    pares_reservados = _planejar_pares_minimos_cruzados(
        tarefas,
        papel=papel,
        taxa_pares_minimos=taxa_pares_minimos,
        ancoras_manuais=ancoras_manuais,
    )

    for idx, (dec, aridade, topo) in enumerate(tarefas):
        ordem_est = contador_estilo_dec[dec]
        contador_estilo_dec[dec] += 1
        estilo = ESTILOS_SUPERFICIE[ordem_est % len(ESTILOS_SUPERFICIE)]
        # ~15% preambulo balanceado uniformemente por decisao para manter Cramer's V ~= 0
        tem_preambulo = (ordem_est % 7 == 0) and (estilo != "telegrafico_chat")

        par_info = pares_reservados.get(idx)
        if par_info is not None:
            par_id, fam_id, agravo_forcado = par_info
            origem_dado = "v7_par_minimo"
        else:
            par_id, agravo_forcado = None, None
            fam_id = f"fam_{papel}_{idx:05d}"
            origem_dado = "v7_sintese_manual"

        bp, cursor_manual = _montar_blueprint_unico(
            papel=papel,
            seq_idx=idx,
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
            agravo_forcado=agravo_forcado,
        )
        blueprints.append(bp)

    return blueprints


def gerar_blueprints_auxiliares(
    *,
    papel: str,
    quantidade: int,
    ancoras_manuais: list[AncoraDocumental],
    ano_referencia: int = 2026,
    seed: int = 20261121,
) -> list[BlueprintExemploV7]:
    """Gera blueprints balanceados para artefatos auxiliares (``dev_cal_limiares`` ou reserva)."""
    rng = random.Random(f"{seed}|aux|{papel}")
    combos_estrutura = [
        (1, "unico"),
        (2, "independente"),
        (2, "linear"),
        (3, "linear"),
        (3, "convergente"),
        (3, "divergente"),
        (4, "misto"),
    ]
    cursor_manual = 0
    saida: list[BlueprintExemploV7] = []
    for idx in range(quantidade):
        dec = DECISOES_K5[idx % len(DECISOES_K5)]
        aridade, topo = combos_estrutura[(idx // len(DECISOES_K5)) % len(combos_estrutura)]
        estilo = ESTILOS_SUPERFICIE[(idx // (len(DECISOES_K5) * 2)) % len(ESTILOS_SUPERFICIE)]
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
            familia_id=f"fam_{papel}_{idx:05d}",
            origem_dado="v7_sintese_manual",
            rng=rng,
            ancoras_manuais=ancoras_manuais,
            cursor_manual=cursor_manual,
            ano_referencia=ano_referencia,
        )
        saida.append(bp)
    return saida
