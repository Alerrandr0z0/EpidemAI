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
    LOCAIS_DISJUNTOS_POR_PAPEL,
    PERIODOS_DISJUNTOS_POR_PAPEL,
    AncoraDocumental,
    construir_perfil_realizacao,
    sortear_combinacao_slots,
)
from .schema_desenho_v7 import derivar_tabela_viabilidade_3d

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


def _aplicar_ordem_discurso(aridade: int, deps_lista: list[list[str]], eh_reversa: bool) -> list[int]:
    ordens = list(range(aridade))
    if not eh_reversa:
        return ordens
    for idx_filho in range(aridade):
        if deps_lista[idx_filho]:
            ordens[0], ordens[idx_filho] = ordens[idx_filho], ordens[0]
            return ordens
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
            "cenario_canonico_id": self.cenario_canonico_id,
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
    local_forcado: str | None = None,
    periodo_forcado: str | None = None,
    taxa_arestas_reversas: float = 0.08,
    proporcao_conectivos_neutros: float = 0.65,
) -> tuple[BlueprintExemploV7, int]:
    deps_lista = construir_arestas_padrao_dag(aridade, topologia)
    densidade = "eliptica_historico" if estilo == "indireto_eliptico_historico" else rng.choice(DENSIDADES_SLOTS[:3])
    perfil_real = construir_perfil_realizacao(
        estilo,
        densidade,
        seed_chave=f"{papel}|{seq_idx}",
        tem_preambulo=tem_preambulo,
    )
    eh_reversa = bool(aridade >= 2 and any(deps_lista) and rng.random() < taxa_arestas_reversas)
    ordens = _aplicar_ordem_discurso(aridade, deps_lista, eh_reversa)

    eh_neutro = rng.random() < proporcao_conectivos_neutros
    conectivo = rng.choice(CONECTIVOS_NEUTROS) if eh_neutro else rng.choice(CONECTIVOS_EXPLICITOS)

    comps: list[BlueprintComponenteV7] = []
    for i in range(aridade):
        eh_indice_discurso = ordens[i] == 0
        dec_comp = decisao_idx if eh_indice_discurso else _escolher_decisao_filho(decisao_idx, rng)
        slots, cursor_manual = sortear_combinacao_slots(
            papel=papel,
            decisao=dec_comp,
            densidade=densidade,
            rng=rng,
            ancoras_manuais=ancoras_manuais,
            cursor_manual=cursor_manual,
            ano_referencia=ano_referencia,
            agravo_forcado=(agravo_forcado if eh_indice_discurso else None),
            local_forcado=(local_forcado if eh_indice_discurso else None),
            periodo_forcado=(periodo_forcado if eh_indice_discurso else None),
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

    ordenados = sorted(comps, key=lambda c: c.ordem_discurso)
    cenario_id = f"{topologia}|" + "+".join(
        str(c.slots.get("cenario_canonico_id", c.decisao)) for c in ordenados
    )
    return (
        BlueprintExemploV7(
            blueprint_id=f"bp_{papel}_{seq_idx:05d}",
            papel=papel,
            familia_id=familia_id,
            raiz_id=f"raiz_{papel}_{seq_idx:05d}",
            template_id=f"tpl_{papel}_{topologia}_{estilo}_{seq_idx % 12:02d}",
            cenario_canonico_id=cenario_id,
            decisao_indice=decisao_idx,
            aridade=aridade,
            topologia=topologia,
            estilo=perfil_real.estilo,
            densidade_slots=perfil_real.densidade,
            tem_preambulo=perfil_real.tem_preambulo,
            tem_historico=perfil_real.tem_historico,
            tipo_conectivo="neutro" if eh_neutro else "explicito",
            conectivo_sugerido=conectivo,
            eh_ordem_reversa=eh_reversa,
            par_minimo_id=par_minimo_id,
            origem_dado=origem_dado,
            componentes=comps,
        ),
        cursor_manual,
    )


@dataclass(frozen=True)
class _ReservaParMinimo:
    par_id: str
    familia_id: str
    agravo: str
    estilo: str
    tem_preambulo: bool
    local: str
    periodo: str


def _chaves_estruturais_ordenadas(tarefas: list[tuple[str, int, str]]) -> list[tuple[int, str]]:
    preferencia = [(1, "unico"), (2, "independente"), (2, "linear")]
    existentes = {(ar, top) for _d, ar, top in tarefas}
    ordenadas = [c for c in preferencia if c in existentes]
    restantes = sorted(existentes - set(ordenadas))
    return ordenadas + restantes


def _planejar_pares_minimos_cruzados(
    tarefas: list[tuple[str, int, str]],
    *,
    papel: str,
    taxa_pares_minimos: float,
    ancoras_manuais: list[AncoraDocumental],
    rng: random.Random,
) -> dict[int, _ReservaParMinimo]:
    """Reserva pares mínimos reais dentro da mesma célula ``(aridade, topologia)`` nas 3 fronteiras."""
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
    contador = 0
    for dec_a, dec_b in _FRONTEIRAS_PARES_MINIMOS:
        criados_f = 0
        for ar, top in combos_ord:
            lista_a = [i for i in por_celula.get((dec_a, ar, top), []) if i not in reservados]
            lista_b = [i for i in por_celula.get((dec_b, ar, top), []) if i not in reservados]
            for idx_a, idx_b in zip(lista_a, lista_b, strict=False):
                if criados_f >= teto_por_fronteira:
                    break
                estilo_par = ESTILOS_SUPERFICIE[contador % len(ESTILOS_SUPERFICIE)]
                agravos_pool = agravos_doc_disp if "documental" in (dec_a, dec_b) else AGRAVOS_CATALOGO
                info = _ReservaParMinimo(
                    par_id=f"pm_{papel}_{contador:04d}",
                    familia_id=f"fam_pm_{papel}_{contador:04d}",
                    agravo=agravos_pool[contador % len(agravos_pool)],
                    estilo=estilo_par,
                    tem_preambulo=(contador % 7 == 0) and (estilo_par != "telegrafico_chat"),
                    local=rng.choice(LOCAIS_DISJUNTOS_POR_PAPEL[papel]),
                    periodo=rng.choice(PERIODOS_DISJUNTOS_POR_PAPEL[papel]),
                )
                reservados[idx_a] = info
                reservados[idx_b] = info
                contador += 1
                criados_f += 1
            if criados_f >= teto_por_fronteira:
                break
    return reservados


def gerar_blueprints_de_plano(
    *,
    papel: str,
    plano_papel: dict[str, Any],
    ancoras_manuais: list[AncoraDocumental],
    taxa_pares_minimos: float = 0.20,
    taxa_arestas_reversas: float = 0.08,
    proporcao_conectivos_neutros: float = 0.65,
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
        rng=rng,
    )

    for idx, (dec, aridade, topo) in enumerate(tarefas):
        par_info = pares_reservados.get(idx)
        if par_info is not None:
            estilo = par_info.estilo
            tem_preambulo = par_info.tem_preambulo
            par_id, fam_id = par_info.par_id, par_info.familia_id
            agravo_f, local_f, periodo_f = par_info.agravo, par_info.local, par_info.periodo
            origem_dado = "v7_par_minimo"
        else:
            ordem_est = contador_estilo_dec[dec]
            contador_estilo_dec[dec] += 1
            estilo = ESTILOS_SUPERFICIE[ordem_est % len(ESTILOS_SUPERFICIE)]
            tem_preambulo = (ordem_est % 7 == 0) and (estilo != "telegrafico_chat")
            par_id, agravo_f, local_f, periodo_f = None, None, None, None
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
            agravo_forcado=agravo_f,
            local_forcado=local_f,
            periodo_forcado=periodo_f,
            taxa_arestas_reversas=taxa_arestas_reversas,
            proporcao_conectivos_neutros=proporcao_conectivos_neutros,
        )
        blueprints.append(bp)

    return blueprints


def _tarefas_auxiliares(
    *,
    quantidade: int,
    plano_papel: dict[str, Any] | None,
    fator_escala: float,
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
        return tarefas[:quantidade] if quantidade > 0 else tarefas

    viabilidade = derivar_tabela_viabilidade_3d()
    combos = [(ar, top) for ar, topos in sorted(viabilidade.items()) for top in topos]
    saida: list[tuple[str, int, str]] = []
    for idx in range(quantidade):
        dec = DECISOES_K5[idx % len(DECISOES_K5)]
        ar, top = combos[(idx // len(DECISOES_K5)) % len(combos)]
        saida.append((dec, ar, top))
    return saida


def gerar_blueprints_auxiliares(
    *,
    papel: str,
    quantidade: int,
    ancoras_manuais: list[AncoraDocumental],
    plano_papel: dict[str, Any] | None = None,
    fator_escala: float = 0.25,
    taxa_arestas_reversas: float = 0.08,
    proporcao_conectivos_neutros: float = 0.65,
    ano_referencia: int = 2026,
    seed: int = 20261121,
) -> list[BlueprintExemploV7]:
    """Gera blueprints auxiliares espelhando o plano MILP (reserva) ou todas as células 3D viáveis."""
    rng = random.Random(f"{seed}|aux|{papel}")
    tarefas = _tarefas_auxiliares(quantidade=quantidade, plano_papel=plano_papel, fator_escala=fator_escala)
    rng.shuffle(tarefas)
    cursor_manual = 0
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
            familia_id=f"fam_{papel}_aux_{idx:05d}",
            origem_dado="v7_sintese_manual",
            rng=rng,
            ancoras_manuais=ancoras_manuais,
            cursor_manual=cursor_manual,
            ano_referencia=ano_referencia,
            taxa_arestas_reversas=taxa_arestas_reversas,
            proporcao_conectivos_neutros=proporcao_conectivos_neutros,
        )
        saida.append(bp)
    return saida
