"""Planejador determinístico de Blueprints enxutos, pares mínimos reais e cotas MILP (ADR-007 v1.1.7)."""

from __future__ import annotations

from collections import defaultdict
import copy
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from datetime import date, datetime
import hashlib
import json
import random
from typing import Any
import unicodedata
import warnings

from .particoes import DECISOES_K5
from .recursos import (
    AGRAVOS_CATALOGO,
    AGRAVOS_POR_NOME,
    AGRAVOS_SEM_BAIRRO_EXPORT,
    DENSIDADES_SLOTS,
    ESTILOS_SUPERFICIE,
    MODOS_RELACAO_DISCURSO,
    MOTIVOS_CLARIFICAR_CATALOGO,
    AncoraDocumental,
    ValidadoresRecursos,
    combinacao_executar_compativel,
    construir_perfil_realizacao,
    particionar_paragrafos_manuais_por_papel,
    sortear_combinacao_slots,
    sortear_local_estratificado,
)
from .desenho import derivar_tabela_viabilidade_3d
from .tempo_canonico import (
    ENVELOPES_TEMPORAIS_POR_PAPEL,
    PeriodoCanonico,
    sortear_periodo_canonico,
)

VERSAO_PLANEJADOR = "v7.1.7"

_MODO_EXPLICITO = "explicita"
_MODO_IMPLICITO = "implicita"
_ESTILO_ELIPTICO = "indireto_eliptico_historico"
_ESTILO_TELEGRAFICO = "telegrafico_chat"
_MOTIVO_PREMISSA_LOCAL_CONFLITANTE = next(
    m for m in MOTIVOS_CLARIFICAR_CATALOGO if m.codigo == "premissa_local_conflitante"
)

_FRONTEIRAS_PARES_MINIMOS_ASCII: tuple[tuple[str, str], ...] = (
    ("executar", "documental"),
    ("executar", "clarificar"),
    ("fora_escopo", "nao_respondivel"),
)


def _sem_acentos(texto: str) -> str:
    base = unicodedata.normalize("NFD", str(texto))
    return "".join(c for c in base if unicodedata.category(c) != "Mn").lower()


_DECISOES_ORDENADAS: tuple[str, ...] = (
    tuple(DECISOES_K5) if isinstance(DECISOES_K5, (tuple, list)) else tuple(sorted(DECISOES_K5))
)
_DECISOES_CANONICAS: dict[str, str] = {_sem_acentos(d): d for d in _DECISOES_ORDENADAS}


def _canonizar_decisao(decisao: str) -> str:
    """Mapeia qualquer grafia (com/sem acento) para a grafia canônica de ``DECISOES_K5``."""
    canon = _DECISOES_CANONICAS.get(_sem_acentos(decisao))
    if canon is None:
        raise ValueError(f"decisão fora de DECISOES_K5: {decisao!r}")
    return canon


def _fronteiras_canonicas() -> tuple[tuple[str, str], ...]:
    return tuple(
        (_canonizar_decisao(a), _canonizar_decisao(b)) for a, b in _FRONTEIRAS_PARES_MINIMOS_ASCII
    )


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=str)
    raise TypeError(f"objeto não serializável no blueprint: {type(obj).__name__}")


# --------------------------------------------------------------------------------------
# DAG
# --------------------------------------------------------------------------------------


def _edges_linear(aridade: int) -> list[list[str]]:
    return [[]] + [[f"c{i - 1}"] for i in range(1, aridade)]


def _edges_convergente(aridade: int) -> list[list[str]]:
    edges: list[list[str]] = [[] for _ in range(aridade)]
    edges[aridade - 1] = [f"c{j}" for j in range(aridade - 1)]
    return edges


def _edges_divergente(aridade: int) -> list[list[str]]:
    return [[]] + [["c0"] for _ in range(1, aridade)]


def construir_arestas_padrao_dag(aridade: int, topologia: str) -> list[list[str]]:
    """Constroi lista de ``depende_de`` canônica coerente com ``classificar_topologia_componentes``."""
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


def _topologia_tem_dependencia(aridade: int, topologia: str) -> bool:
    return any(construir_arestas_padrao_dag(aridade, topologia))


def _aplicar_ordem_discurso(
    aridade: int,
    deps_lista: list[list[str]],
    eh_reversa: bool,
    rng: random.Random | None = None,
    proibir_filho_convergente: bool = False,
) -> list[int]:
    if not eh_reversa:
        return list(range(aridade))
    pares = [
        (int(dep[1:]), idx_filho)
        for idx_filho in range(aridade)
        for dep in deps_lista[idx_filho]
        if not (proibir_filho_convergente and len(deps_lista[idx_filho]) >= 2)
    ]
    if not pares:
        raise ValueError("ordem reversa exige ao menos uma aresta de dependência")
    _, idx_filho = rng.choice(pares) if rng is not None else pares[0]
    ordens = [0] * aridade
    ordem_atual = 1
    for k in range(aridade):
        if k != idx_filho:
            ordens[k] = ordem_atual
            ordem_atual += 1
    return ordens


# --------------------------------------------------------------------------------------
# Contratos de saída
# --------------------------------------------------------------------------------------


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
        """SHA-256 canônico da especificação (inclui ``VERSAO_PLANEJADOR``) para cache."""
        canon = json.dumps(
            {"planejador": VERSAO_PLANEJADOR, "spec": self.para_dict()},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            default=_json_default,
        )
        return hashlib.sha256(canon.encode()).hexdigest()


# --------------------------------------------------------------------------------------
# Posições estáveis (ranks)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _PosicaoTarefa:
    rank_decisao: int
    rank_modo: int | None
    rank_doc: int | None


def _calcular_posicoes(tarefas: list[tuple[str, int, str]]) -> list[_PosicaoTarefa]:
    doc = _canonizar_decisao("documental")
    por_decisao: dict[str, int] = defaultdict(int)
    por_classe: dict[bool, int] = {False: 0, True: 0}
    n_doc = 0
    saida: list[_PosicaoTarefa] = []
    for dec, ar, top in tarefas:
        rd = por_decisao[dec]
        por_decisao[dec] += 1
        dep = _topologia_tem_dependencia(ar, top)
        rm: int | None = None
        if ar >= 2:
            rm = por_classe[dep]
            por_classe[dep] += 1
        rdoc: int | None = None
        if dec == doc:
            rdoc = n_doc
            n_doc += 1
        saida.append(_PosicaoTarefa(rd, rm, rdoc))
    return saida


def _cursor_inicial_ancoras(
    *,
    seed: int,
    prefixo: str,
    papel: str,
    idx_tarefa: int,
    rank_doc: int | None,
    n_ancoras: int,
) -> int:
    if n_ancoras <= 0:
        return 0
    if rank_doc is not None:
        return rank_doc % n_ancoras
    h = hashlib.blake2b(
        f"{seed}|{prefixo}|{papel}|cur|{idx_tarefa}".encode(),
        digest_size=8,
    ).digest()
    return int.from_bytes(h, "big") % n_ancoras


def _validar_modos_relacao() -> None:
    if _MODO_EXPLICITO not in MODOS_RELACAO_DISCURSO:
        raise ValueError(
            f"MODOS_RELACAO_DISCURSO deve conter {_MODO_EXPLICITO!r}; recebido {tuple(MODOS_RELACAO_DISCURSO)!r}",
        )


def _modo_por_rank(rank: int | None) -> str | None:
    if rank is None:
        return None
    return MODOS_RELACAO_DISCURSO[rank % len(MODOS_RELACAO_DISCURSO)]


def _resolver_ano_referencia(papel: str, ano_referencia: int | None) -> int:
    if papel not in ENVELOPES_TEMPORAIS_POR_PAPEL:
        raise ValueError(f"papel sem envelope temporal: {papel!r}")
    if ano_referencia is not None:
        return int(ano_referencia)
    return int(ENVELOPES_TEMPORAIS_POR_PAPEL[papel].data_referencia.year)


def _validar_taxa(nome: str, valor: float) -> None:
    if not 0.0 <= float(valor) <= 1.0:
        raise ValueError(f"{nome} deve estar em [0, 1]; recebido {valor!r}")


# --------------------------------------------------------------------------------------
# Pares mínimos
# --------------------------------------------------------------------------------------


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
    tem_historico: bool
    eh_reversa: bool
    modo_relacao: str | None
    agravo: str
    metrica: str
    local: str
    periodo_canonico: PeriodoCanonico
    decisoes_filhos: tuple[str, ...]
    seed_filhos: str
    cursor_manual_filhos: int
    variante_template: int


def _escolher_decisao_filho(rng: random.Random, *, permitir_documental: bool) -> str:
    opcoes = _DECISOES_ORDENADAS
    if not permitir_documental:
        doc = _canonizar_decisao("documental")
        opcoes = tuple(d for d in opcoes if d != doc)
    return rng.choice(opcoes)


def _sortear_reversa(
    aridade: int,
    dependente: bool,
    modo_relacao: str | None,
    taxa: float,
    rng: random.Random,
    *,
    proibir: bool = False,
) -> bool:
    """Ordem reversa só em modo explícito (catáfora contradiz o modo implícito)."""
    if proibir:
        return False
    taxa_efetiva = min(1.0, taxa * len(MODOS_RELACAO_DISCURSO))
    return bool(aridade >= 2 and dependente and modo_relacao == _MODO_EXPLICITO and rng.random() < taxa_efetiva)


def _resolver_superficie(
    *,
    chave_perfil: str,
    aridade: int,
    deps_lista: list[list[str]],
    estilo: str,
    tem_preambulo: bool,
    modo_relacao: str | None,
    par_reserva: _ReservaParMinimo | None,
    taxa_arestas_reversas: float,
    rng: random.Random,
    decisao_idx: str | None = None,
) -> tuple[str, str, str, bool, bool, bool, str | None]:
    if par_reserva is not None:
        return (
            par_reserva.estilo,
            par_reserva.canal,
            par_reserva.densidade,
            par_reserva.tem_preambulo,
            par_reserva.tem_historico,
            par_reserva.eh_reversa,
            par_reserva.modo_relacao,
        )
    densidade = "eliptica_historico" if estilo == _ESTILO_ELIPTICO else rng.choice(DENSIDADES_SLOTS[:3])
    perfil_real = construir_perfil_realizacao(
        estilo, densidade, seed_chave=chave_perfil, tem_preambulo=tem_preambulo,
    )
    proibir_rev = (decisao_idx == "documental") and bool(deps_lista) and not any(0 < len(d) < 2 for d in deps_lista)
    eh_reversa = _sortear_reversa(
        aridade,
        any(deps_lista),
        modo_relacao,
        taxa_arestas_reversas,
        rng,
        proibir=proibir_rev,
    )
    return (
        perfil_real.estilo,
        perfil_real.canal,
        perfil_real.densidade,
        perfil_real.tem_preambulo,
        perfil_real.tem_historico,
        eh_reversa,
        modo_relacao if aridade >= 2 else None,
    )


# --------------------------------------------------------------------------------------
# Herança de slots e materialização de componentes
# --------------------------------------------------------------------------------------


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
    comps: list[BlueprintComponenteV7 | None],
) -> tuple[str | None, str | None, str | None, PeriodoCanonico | None, set[str]]:
    agr: str | None = None
    loc: str | None = None
    per: str | None = None
    per_can: PeriodoCanonico | None = None
    for dep in deps_comp:
        pai = comps[int(dep[1:])]
        if pai is None:
            raise ValueError(f"pai {dep} ainda não materializado (violação da ordem topológica)")
        slots_pai = pai.slots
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
    comps: list[BlueprintComponenteV7 | None],
    par_reserva: _ReservaParMinimo | None,
    agravo_forcado: str | None,
    local_forcado: str | None,
    periodo_forcado: str | None,
    periodo_canonico_forcado: PeriodoCanonico | None,
) -> tuple[str | None, str | None, str | None, PeriodoCanonico | None, set[str]]:
    if par_reserva is not None:
        eh_indice = ordens[idx_comp] == 0
        eh_pai = any(f"c{idx_comp}" in deps for deps in deps_lista)
        if eh_indice or deps_lista[idx_comp] or eh_pai:
            herdados = {"agravo", "local", "periodo"} if deps_lista[idx_comp] else set()
            return (
                par_reserva.agravo,
                par_reserva.local,
                par_reserva.periodo_canonico.texto,
                par_reserva.periodo_canonico,
                herdados,
            )
        return None, None, None, None, set()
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
    comps: list[BlueprintComponenteV7 | None],
    par_reserva: _ReservaParMinimo | None,
    rng: random.Random,
    ancoras_manuais: list[AncoraDocumental],
    cursor_manual: int,
    ano_referencia: int,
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
    rng_comp = random.Random(f"{par_reserva.seed_filhos}|{cid}") if (fixar_fundo and par_reserva is not None) else rng
    cur_comp = (par_reserva.cursor_manual_filhos + i) if (fixar_fundo and par_reserva is not None) else cursor_manual
    proibidos_ood: set[str] = set()
    if cid in nos_pais and dec_comp == "fora_escopo":
        proibidos_ood.add("prescricao_clinica_individual")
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
        metrica_forcada=par_reserva.metrica if (par_reserva is not None and eh_indice) else None,
        no_conectado_dag=bool(deps_lista[i]) or (cid in nos_pais),
        slots_bloqueados_clarificar=bloqueados_clar or None,
        ancoras_excluidas=ancoras_usadas or None,
        motivos_ood_excluidos=motivos_ood_usados or None,
        motivos_ood_proibidos=proibidos_ood or None,
    )
    if "ancora_manual" in slots:
        ancoras_usadas.add(str(slots["ancora_manual"]["ancora_id"]))
    cod_ood = slots.get("motivo_impossivel") or slots.get("motivo_fora_escopo")
    if cod_ood:
        motivos_ood_usados.add(str(cod_ood))
    comp = BlueprintComponenteV7(
        id=cid,
        decisao=dec_comp,
        depende_de=list(deps_lista[i]),
        ordem_discurso=ordens[i],
        tem_anafora=bool(deps_lista[i]),
        slots=slots,
    )
    return comp, (cursor_manual if fixar_fundo else novo_cursor)


def _slot_presente_em_irmaos(
    comp: BlueprintComponenteV7,
    slot_alvo: str,
    comps_final: list[BlueprintComponenteV7],
    par_reserva: _ReservaParMinimo | None,
) -> bool:
    """Verifica se algum componente irmão preenche ``slot_alvo`` preservando invariante de par mínimo."""
    if par_reserva is not None and comp.ordem_discurso != 0:
        if any(bool(oc.slots.get(slot_alvo)) for oc in comps_final if oc.id != comp.id and oc.ordem_discurso != 0):
            return True
        if slot_alvo == "local" and bool(par_reserva.local):
            return True
        return slot_alvo == "agravo" and bool(par_reserva.agravo)
    return any(bool(oc.slots.get(slot_alvo)) for oc in comps_final if oc.id != comp.id)


def _aplicar_motivo_premissa_local_conflitante(slots: dict[str, Any]) -> None:
    mot = _MOTIVO_PREMISSA_LOCAL_CONFLITANTE
    slots["tipo_ambiguidade"] = mot.tipo_ambiguidade
    slots["motivo_ambiguo"] = mot.codigo
    slots["slot_ausente_ou_ambiguo"] = mot.slot_alvo
    slots["descricao_motivo"] = mot.descricao
    slots["cenario_canonico_id"] = f"clar|{mot.tipo_ambiguidade}|{mot.codigo}"
    slots["leituras_possiveis"] = list(mot.leituras_possiveis)
    slots["n_interpretacoes"] = len(mot.leituras_possiveis)


def _ressortear_clarificar_sem_referente_agravo(
    *,
    idx_c: int,
    comp: BlueprintComponenteV7,
    comps_ref: list[BlueprintComponenteV7 | None],
    papel: str,
    densidade: str,
    ordens: list[int],
    deps_lista: list[list[str]],
    nos_pais: set[str],
    par_reserva: _ReservaParMinimo | None,
    ancoras_manuais: list[AncoraDocumental],
    ano_referencia: int,
    agravo_forcado: str | None,
    local_forcado: str | None,
    periodo_forcado: str | None,
    periodo_canonico_forcado: PeriodoCanonico | None,
    chave_bp: str,
) -> dict[str, Any]:
    agr_i, loc_i, per_i, per_can_i, slots_herdados = _resolver_heranca_slots(
        idx_c,
        ordens=ordens,
        deps_lista=deps_lista,
        comps=comps_ref,
        par_reserva=par_reserva,
        agravo_forcado=agravo_forcado,
        local_forcado=local_forcado,
        periodo_forcado=periodo_forcado,
        periodo_canonico_forcado=periodo_canonico_forcado,
    )
    bloqueados = set(slots_herdados) | {"agravo"}
    eh_indice = comp.ordem_discurso == 0
    chave_iso = par_reserva.seed_filhos if (par_reserva is not None and not eh_indice) else chave_bp
    slots_novos, _ = sortear_combinacao_slots(
        papel=papel,
        decisao="clarificar",
        densidade=densidade,
        rng=random.Random(f"sanear_ref|{chave_iso}|{comp.id}"),
        ancoras_manuais=ancoras_manuais,
        cursor_manual=0,
        ano_referencia=ano_referencia,
        agravo_forcado=par_reserva.agravo if (par_reserva is not None and eh_indice) else agr_i,
        local_forcado=par_reserva.local if (par_reserva is not None and eh_indice) else loc_i,
        periodo_forcado=per_i,
        periodo_canonico_forcado=(
            par_reserva.periodo_canonico if (par_reserva is not None and eh_indice) else per_can_i
        ),
        metrica_forcada=par_reserva.metrica if (par_reserva is not None and eh_indice) else None,
        no_conectado_dag=bool(comp.depende_de) or (comp.id in nos_pais),
        slots_bloqueados_clarificar=bloqueados,
    )
    return slots_novos


def _sanear_referente_local_com_irmas(
    comps_final: list[BlueprintComponenteV7],
    par_reserva: _ReservaParMinimo | None,
    *,
    papel: str,
    ano_referencia: int,
) -> None:
    for comp in comps_final:
        if comp.decisao != "clarificar" or comp.slots.get("motivo_ambiguo") != "referente_local_sem_ancora":
            continue
        if not _slot_presente_em_irmaos(comp, "local", comps_final, par_reserva):
            continue
        _aplicar_motivo_premissa_local_conflitante(comp.slots)
        ValidadoresRecursos.validar_slots_semantica(comp.slots, papel=papel, ano_referencia=ano_referencia)


def _sanear_referentes_sem_ancora_com_irmas(
    *,
    comps_final: list[BlueprintComponenteV7],
    papel: str,
    densidade: str,
    ordens: list[int],
    deps_lista: list[list[str]],
    nos_pais: set[str],
    par_reserva: _ReservaParMinimo | None,
    ancoras_manuais: list[AncoraDocumental],
    ano_referencia: int,
    agravo_forcado: str | None,
    local_forcado: str | None,
    periodo_forcado: str | None,
    periodo_canonico_forcado: PeriodoCanonico | None,
    chave_bp: str,
) -> None:
    comps_ref: list[BlueprintComponenteV7 | None] = list(comps_final)
    for _ in range(2):
        alterado = False
        for idx_c, comp in enumerate(comps_final):
            if comp.decisao != "clarificar" or comp.slots.get("motivo_ambiguo") != "referente_agravo_sem_ancora":
                continue
            if not _slot_presente_em_irmaos(comp, "agravo", comps_final, par_reserva):
                continue
            comp.slots = _ressortear_clarificar_sem_referente_agravo(
                idx_c=idx_c,
                comp=comp,
                comps_ref=comps_ref,
                papel=papel,
                densidade=densidade,
                ordens=ordens,
                deps_lista=deps_lista,
                nos_pais=nos_pais,
                par_reserva=par_reserva,
                ancoras_manuais=ancoras_manuais,
                ano_referencia=ano_referencia,
                agravo_forcado=agravo_forcado,
                local_forcado=local_forcado,
                periodo_forcado=periodo_forcado,
                periodo_canonico_forcado=periodo_canonico_forcado,
                chave_bp=chave_bp,
            )
            alterado = True
        if not alterado:
            break
    _sanear_referente_local_com_irmas(comps_final, par_reserva, papel=papel, ano_referencia=ano_referencia)


def _sequencia_materializacao(
    aridade: int,
    ordens: list[int],
    decisao_idx: str,
    par_reserva: _ReservaParMinimo | None,
    rng: random.Random,
    permitir_documental: bool,
    deps_lista: list[list[str]] | None = None,
) -> list[tuple[int, str]]:
    if par_reserva is None:
        resultado = []
        for i in range(aridade):
            if ordens[i] == 0:
                if decisao_idx == "documental" and deps_lista is not None and len(deps_lista[i]) >= 2:
                    raise ValueError(
                        f"invariante violada: documental atribuído ao nó c{i} com len(depende_de)={len(deps_lista[i])} >= 2"
                    )
                resultado.append((i, decisao_idx))
            else:
                permitir_doc_i = permitir_documental and not (
                    deps_lista is not None and len(deps_lista[i]) >= 2
                )
                resultado.append((i, _escolher_decisao_filho(rng, permitir_documental=permitir_doc_i)))
        return resultado
    filhos_idx = [i for i in range(aridade) if ordens[i] != 0]
    if len(filhos_idx) != len(par_reserva.decisoes_filhos):
        raise ValueError("par reservado incompatível com a aridade do blueprint")
    plano_mat = [(i, par_reserva.decisoes_filhos[pos]) for pos, i in enumerate(filhos_idx)]
    plano_mat.append((ordens.index(0), decisao_idx))
    return plano_mat


def _montar_blueprint_unico(
    *,
    papel: str,
    idx_tarefa: int,
    decisao_idx: str,
    aridade: int,
    topologia: str,
    estilo: str,
    tem_preambulo: bool,
    modo_relacao: str | None,
    par_minimo_id: str | None,
    familia_id: str,
    origem_dado: str,
    variante_template: int,
    rng: random.Random,
    ancoras_manuais: list[AncoraDocumental],
    cursor_manual: int,
    ano_referencia: int,
    agravo_forcado: str | None = None,
    local_forcado: str | None = None,
    periodo_forcado: str | None = None,
    periodo_canonico_forcado: PeriodoCanonico | None = None,
    par_reserva: _ReservaParMinimo | None = None,
    prefixo_id: str = "bp",
    prefixo_raiz: str = "raiz",
    taxa_arestas_reversas: float = 0.08,
) -> BlueprintExemploV7:
    deps_lista = construir_arestas_padrao_dag(aridade, topologia)
    est, canal, densidade, tem_pre, tem_hist, eh_rev, modo_rel = _resolver_superficie(
        chave_perfil=f"{prefixo_id}|{papel}|{idx_tarefa}",
        aridade=aridade,
        deps_lista=deps_lista,
        estilo=estilo,
        tem_preambulo=tem_preambulo,
        modo_relacao=modo_relacao,
        par_reserva=par_reserva,
        taxa_arestas_reversas=taxa_arestas_reversas,
        rng=rng,
        decisao_idx=decisao_idx,
    )
    if eh_rev and modo_rel != _MODO_EXPLICITO:
        raise ValueError(f"ordem reversa exige modo explícito (modo_relacao={modo_rel!r})")
    ordens = _aplicar_ordem_discurso(
        aridade,
        deps_lista,
        eh_rev,
        rng=(None if par_reserva is not None else rng),
        proibir_filho_convergente=(decisao_idx == "documental"),
    )
    nos_pais = {dep for deps in deps_lista for dep in deps}
    ancoras_usadas: set[str] = set()
    motivos_ood_usados: set[str] = set()
    comps: list[BlueprintComponenteV7 | None] = [None] * aridade

    seq = _sequencia_materializacao(
        aridade, ordens, decisao_idx, par_reserva, rng, bool(ancoras_manuais), deps_lista=deps_lista
    )
    for i, dec_comp in seq:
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
        comps[i] = comp

    comps_final = [c for c in comps if c is not None]
    if len(comps_final) != aridade:
        raise RuntimeError("componente não materializado")
    _sanear_referentes_sem_ancora_com_irmas(
        comps_final=comps_final,
        papel=papel,
        densidade=densidade,
        ordens=ordens,
        deps_lista=deps_lista,
        nos_pais=nos_pais,
        par_reserva=par_reserva,
        ancoras_manuais=ancoras_manuais,
        ano_referencia=ano_referencia,
        agravo_forcado=agravo_forcado,
        local_forcado=local_forcado,
        periodo_forcado=periodo_forcado,
        periodo_canonico_forcado=periodo_canonico_forcado,
        chave_bp=f"{prefixo_id}|{papel}|{idx_tarefa}",
    )
    ordenados = sorted(comps_final, key=lambda c: c.ordem_discurso)
    cenario_id = f"{topologia}|" + "+".join(
        str(c.slots.get("cenario_canonico_id", c.decisao)) for c in ordenados
    )
    return BlueprintExemploV7(
        blueprint_id=f"{prefixo_id}_{papel}_{idx_tarefa:05d}",
        papel=papel,
        familia_id=familia_id,
        raiz_id=f"{prefixo_raiz}_{papel}_{idx_tarefa:05d}",
        template_id=f"tpl_{papel}_{topologia}_{est}_{variante_template % 12:02d}",
        cenario_canonico_id=cenario_id,
        decisao_indice=decisao_idx,
        aridade=aridade,
        topologia=topologia,
        estilo=est,
        canal=canal,
        densidade_slots=densidade,
        data_referencia=ENVELOPES_TEMPORAIS_POR_PAPEL[papel].data_referencia.isoformat(),
        tem_preambulo=tem_pre,
        tem_historico=tem_hist,
        modo_relacao=modo_rel,
        eh_ordem_reversa=eh_rev,
        par_minimo_id=par_minimo_id,
        origem_dado=origem_dado,
        componentes=comps_final,
    )


def _chaves_estruturais_ordenadas(tarefas: list[tuple[str, int, str]]) -> list[tuple[int, str]]:
    preferencia = [(1, "unico"), (2, "independente"), (2, "linear")]
    existentes = {(ar, top) for _d, ar, top in tarefas}
    ordenadas = [c for c in preferencia if c in existentes]
    return ordenadas + sorted(existentes - set(ordenadas))


def _escolher_agravo_metrica_par(
    agravos_pool: list[str],
    contador: int,
    gran_ef: str | None,
    rng: random.Random,
) -> tuple[str, str]:
    inicio = contador % len(agravos_pool)
    for k in range(len(agravos_pool)):
        ag = agravos_pool[(inicio + k) % len(agravos_pool)]
        mets = [
            m for m in AGRAVOS_POR_NOME[ag].metricas_compativeis
            if combinacao_executar_compativel(ag, m, granularidade_local=gran_ef)[0]
        ]
        if mets:
            return ag, rng.choice(mets)
    raise ValueError(
        f"nenhum agravo com métrica compatível para o par {contador} (granularidade={gran_ef!r})",
    )


def _construir_reserva_par(
    *,
    contador: int,
    papel: str,
    ar: int,
    top: str,
    dec_a: str,
    dec_b: str,
    modo_relacao: str | None,
    agravos_doc_disp: list[str],
    permitir_documental: bool,
    taxa_arestas_reversas: float,
    seed: int,
) -> _ReservaParMinimo:
    rng = random.Random(f"{seed}|{papel}|par|{contador}")
    deps = construir_arestas_padrao_dag(ar, top)
    est = ESTILOS_SUPERFICIE[contador % len(ESTILOS_SUPERFICIE)]
    dens = "eliptica_historico" if est == _ESTILO_ELIPTICO else rng.choice(DENSIDADES_SLOTS[:3])
    tem_pre = (contador % 7 == 0) and (est != _ESTILO_TELEGRAFICO)
    perfil = construir_perfil_realizacao(
        est, dens, seed_chave=f"pm|{papel}|{contador}", tem_preambulo=tem_pre,
    )
    eh_doc = "documental" in (_sem_acentos(dec_a), _sem_acentos(dec_b))
    proibir_rev = eh_doc and bool(deps) and not any(0 < len(d) < 2 for d in deps)
    eh_rev = _sortear_reversa(ar, any(deps), modo_relacao, taxa_arestas_reversas, rng, proibir=proibir_rev)
    agravos_pool = agravos_doc_disp if eh_doc else list(AGRAVOS_CATALOGO)
    permitir_bairro_par = any(ag not in AGRAVOS_SEM_BAIRRO_EXPORT for ag in agravos_pool)
    loc_obj = sortear_local_estratificado(papel, rng, permitir_bairro=permitir_bairro_par)
    gran_ef = loc_obj.granularidade if dens != "minima" else None
    agravo_par, metrica_par = _escolher_agravo_metrica_par(agravos_pool, contador, gran_ef, rng)
    ordens = _aplicar_ordem_discurso(ar, deps, eh_rev, rng=None, proibir_filho_convergente=eh_doc)
    filhos_idx = [i for i in range(ar) if ordens[i] != 0]
    filhos = tuple(
        _escolher_decisao_filho(
            rng,
            permitir_documental=permitir_documental and len(deps[i]) < 2,
        )
        for i in filhos_idx
    )
    return _ReservaParMinimo(
        par_id=f"pm_{papel}_{contador:04d}",
        familia_id=f"fam_pm_{papel}_{contador:04d}",
        aridade=ar,
        topologia=top,
        estilo=est,
        canal=perfil.canal,
        densidade=dens,
        tem_preambulo=tem_pre,
        tem_historico=bool(perfil.tem_historico),
        eh_reversa=eh_rev,
        modo_relacao=modo_relacao if ar >= 2 else None,
        agravo=agravo_par,
        metrica=metrica_par,
        local=loc_obj.nome,
        periodo_canonico=sortear_periodo_canonico(papel, rng),
        decisoes_filhos=filhos,
        seed_filhos=f"pm_filhos|{seed}|{papel}|{contador}",
        cursor_manual_filhos=contador * 17,
        variante_template=contador,
    )


def _coletar_celulas_fronteira(
    por_celula: dict[tuple[str, int, str], list[int]],
    combos_ord: list[tuple[int, str]],
    dec_a: str,
    dec_b: str,
    reservados: dict[int, _ReservaParMinimo],
) -> list[list[Any]]:
    celulas: list[list[Any]] = []
    for ar, top in combos_ord:
        lista_a = [i for i in por_celula.get((dec_a, ar, top), []) if i not in reservados]
        lista_b = [i for i in por_celula.get((dec_b, ar, top), []) if i not in reservados]
        cands = list(zip(lista_a, lista_b, strict=False))
        if cands:
            celulas.append([ar, top, cands, 0])
    return celulas


def _selecionar_pares_rodizio(celulas: list[list[Any]], teto: int) -> list[tuple[int, str, int, int]]:
    escolhidos: list[tuple[int, str, int, int]] = []
    while len(escolhidos) < teto and any(c[3] < len(c[2]) for c in celulas):
        for c in celulas:
            if len(escolhidos) >= teto:
                break
            if c[3] < len(c[2]):
                idx_a, idx_b = c[2][c[3]]
                c[3] += 1
                escolhidos.append((int(c[0]), str(c[1]), idx_a, idx_b))
    return escolhidos


def _planejar_pares_minimos_cruzados(
    tarefas: list[tuple[str, int, str]],
    *,
    papel: str,
    taxa_pares_minimos: float,
    ancoras_manuais: list[AncoraDocumental],
    taxa_arestas_reversas: float,
    seed: int,
) -> tuple[dict[int, _ReservaParMinimo], list[tuple[int, int]]]:
    """Reserva pares completos na mesma ``(aridade, topologia)`` nas 3 fronteiras críticas."""
    if taxa_pares_minimos <= 0.0 or not tarefas:
        return {}, []
    por_celula: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    for idx, chave in enumerate(tarefas):
        por_celula[chave].append(idx)

    agravos_doc_disp = [
        ag for ag in AGRAVOS_CATALOGO if any(ag in a.agravos_compativeis for a in ancoras_manuais)
    ] or list(AGRAVOS_CATALOGO)
    combos_ord = _chaves_estruturais_ordenadas(tarefas)
    fronteiras = _fronteiras_canonicas()
    n_pares_total = max(3, int((len(tarefas) * taxa_pares_minimos) // 2))
    teto_por_fronteira = max(1, (n_pares_total + len(fronteiras) - 1) // len(fronteiras))

    reservados: dict[int, _ReservaParMinimo] = {}
    pares_indices: list[tuple[int, int]] = []
    contador_modo_par: dict[bool, int] = {False: 0, True: 0}
    contador = 0
    for dec_a, dec_b in fronteiras:
        celulas = _coletar_celulas_fronteira(por_celula, combos_ord, dec_a, dec_b, reservados)
        if not celulas:
            warnings.warn(
                f"fronteira {dec_a!r}×{dec_b!r} sem célula (aridade, topologia) comum em {papel!r}",
                stacklevel=2,
            )
            continue
        for ar, top, idx_a, idx_b in _selecionar_pares_rodizio(celulas, teto_por_fronteira):
            modo_par: str | None = None
            if ar >= 2:
                dep = _topologia_tem_dependencia(ar, top)
                modo_par = _modo_por_rank(contador_modo_par[dep])
                contador_modo_par[dep] += 1
            info = _construir_reserva_par(
                contador=contador,
                papel=papel,
                ar=ar,
                top=top,
                dec_a=dec_a,
                dec_b=dec_b,
                modo_relacao=modo_par,
                agravos_doc_disp=agravos_doc_disp,
                permitir_documental=bool(ancoras_manuais),
                taxa_arestas_reversas=taxa_arestas_reversas,
                seed=seed,
            )
            reservados[idx_a] = info
            reservados[idx_b] = info
            pares_indices.append((idx_a, idx_b))
            contador += 1
    return reservados, pares_indices


_CAMPOS_PAR_IDENTICOS: tuple[str, ...] = (
    "papel", "familia_id", "aridade", "topologia", "estilo", "canal", "densidade_slots", "data_referencia",
    "tem_preambulo", "tem_historico", "modo_relacao", "eh_ordem_reversa", "template_id",
)


def _auditar_par_unico(pid: str, membros: list[BlueprintExemploV7]) -> list[str]:
    if len(membros) != 2:
        return [f"{pid}: {len(membros)} membros (esperado 2)"]
    a, b = membros
    erros = [f"{pid}: campo {c!r} difere entre os membros" for c in _CAMPOS_PAR_IDENTICOS if getattr(a, c) != getattr(b, c)]
    if a.decisao_indice == b.decisao_indice:
        erros.append(f"{pid}: ambos os membros têm decisao_indice={a.decisao_indice!r}")
    fundo_a = [(c.id, c.decisao, c.depende_de, c.ordem_discurso, c.slots) for c in a.componentes if c.ordem_discurso != 0]
    fundo_b = [(c.id, c.decisao, c.depende_de, c.ordem_discurso, c.slots) for c in b.componentes if c.ordem_discurso != 0]
    if fundo_a != fundo_b:
        erros.append(f"{pid}: componentes de fundo diferem entre os membros")
    idx_a = next((c for c in a.componentes if c.ordem_discurso == 0), None)
    idx_b = next((c for c in b.componentes if c.ordem_discurso == 0), None)
    if idx_a is None or idx_b is None:
        erros.append(f"{pid}: componente-índice ausente")
        return erros
    ag_a, ag_b = idx_a.slots.get("agravo"), idx_b.slots.get("agravo")
    if ag_a is not None and ag_b is not None and ag_a != ag_b:
        erros.append(f"{pid}: agravo do índice difere ({ag_a!r} × {ag_b!r})")
    return erros


def auditar_pares_minimos(blueprints: list[BlueprintExemploV7]) -> list[str]:
    """Verifica as invariantes de pares mínimos; retorna lista vazia se consistente."""
    por_par: dict[str, list[BlueprintExemploV7]] = defaultdict(list)
    for bp in blueprints:
        if bp.par_minimo_id is not None:
            por_par[bp.par_minimo_id].append(bp)
    problemas: list[str] = []
    for pid, membros in sorted(por_par.items()):
        problemas.extend(_auditar_par_unico(pid, membros))
    return problemas


# --------------------------------------------------------------------------------------
# Geração
# --------------------------------------------------------------------------------------


def _parsear_tarefas_plano(plano_papel: dict[str, Any]) -> list[tuple[str, int, str]]:
    tarefas: list[tuple[str, int, str]] = []
    for aloc in plano_papel["alocacoes"]:
        qtd_sin = int(aloc["v7_sintese"])
        if qtd_sin < 0:
            raise ValueError(f"v7_sintese negativo em {aloc!r}")
        dec = _canonizar_decisao(str(aloc["decisao"]))
        for _ in range(qtd_sin):
            tarefas.append((dec, int(aloc["aridade"]), str(aloc["topologia"])))
    return tarefas


def _exigir_ancoras_se_documental(
    tarefas: list[tuple[str, int, str]],
    ancoras_manuais: list[AncoraDocumental],
    papel: str,
) -> None:
    doc = _canonizar_decisao("documental")
    if not ancoras_manuais and any(dec == doc for dec, _a, _t in tarefas):
        raise ValueError(f"tarefas 'documental' exigem âncoras documentais para o papel {papel!r}")


def _ordem_emissao_pares_primeiro(
    n_tarefas: int,
    pares_lista: list[tuple[int, int]],
    pares_reservados: dict[int, _ReservaParMinimo],
) -> list[int]:
    """Emite todos os pares completos no início (adjacentes) e os demais itens na ordem estável."""
    ordem = [i for a, b in pares_lista for i in (a, b)]
    ordem.extend(i for i in range(n_tarefas) if i not in pares_reservados)
    return ordem


def _parametros_item_plano(
    *,
    papel: str,
    idx_tarefa: int,
    aridade: int,
    pos: _PosicaoTarefa,
    par_info: _ReservaParMinimo | None,
) -> tuple[str, bool, str | None, str | None, str, str, int]:
    if par_info is not None:
        return (
            par_info.estilo,
            par_info.tem_preambulo,
            par_info.modo_relacao,
            par_info.par_id,
            par_info.familia_id,
            "v7_par_minimo",
            par_info.variante_template,
        )
    estilo = ESTILOS_SUPERFICIE[pos.rank_decisao % len(ESTILOS_SUPERFICIE)]
    tem_pre = (pos.rank_decisao % 7 == 0) and (estilo != _ESTILO_TELEGRAFICO)
    modo_rel = _modo_por_rank(pos.rank_modo) if aridade >= 2 else None
    return (estilo, tem_pre, modo_rel, None, f"fam_{papel}_{idx_tarefa:05d}", "v7_sintese_manual", idx_tarefa)


def _exige_modo_explicito_por_ambiguidade_referencial(bp: BlueprintExemploV7) -> bool:
    if bp.modo_relacao != _MODO_IMPLICITO:
        return False
    if not any(c.depende_de for c in bp.componentes):
        return False
    if bp.aridade >= 3 and bp.topologia in {"linear", "divergente"}:
        return True
    return bp.estilo == _ESTILO_ELIPTICO


def _sanear_modo_relacao_implicita_ambiguo(
    blueprints: list[BlueprintExemploV7],
) -> list[BlueprintExemploV7]:
    pares_promover = {
        bp.par_minimo_id
        for bp in blueprints
        if bp.par_minimo_id is not None and _exige_modo_explicito_por_ambiguidade_referencial(bp)
    }
    saida: list[BlueprintExemploV7] = []
    for bp in blueprints:
        deve_promover = _exige_modo_explicito_por_ambiguidade_referencial(bp) or (
            bp.par_minimo_id is not None and bp.par_minimo_id in pares_promover
        )
        if deve_promover and bp.modo_relacao == _MODO_IMPLICITO:
            saida.append(replace(bp, modo_relacao=_MODO_EXPLICITO))
        else:
            saida.append(bp)
    return saida


def gerar_blueprints_de_plano(
    *,
    papel: str,
    plano_papel: dict[str, Any],
    ancoras_manuais: list[AncoraDocumental],
    taxa_pares_minimos: float = 0.20,
    taxa_arestas_reversas: float = 0.08,
    ano_referencia: int | None = None,
    seed: int = 20261121,
    validar_pares: bool = True,
) -> list[BlueprintExemploV7]:
    """Materializa blueprints de síntese a partir do plano testemunha MILP, mantendo pares adjacentes."""
    _validar_modos_relacao()
    _validar_taxa("taxa_pares_minimos", taxa_pares_minimos)
    _validar_taxa("taxa_arestas_reversas", taxa_arestas_reversas)
    ano_ref = _resolver_ano_referencia(papel, ano_referencia)

    tarefas = _parsear_tarefas_plano(plano_papel)
    random.Random(f"{seed}|{papel}").shuffle(tarefas)
    _exigir_ancoras_se_documental(tarefas, ancoras_manuais, papel)
    posicoes = _calcular_posicoes(tarefas)
    pares_reservados, pares_lista = _planejar_pares_minimos_cruzados(
        tarefas,
        papel=papel,
        taxa_pares_minimos=taxa_pares_minimos,
        ancoras_manuais=ancoras_manuais,
        taxa_arestas_reversas=taxa_arestas_reversas,
        seed=seed,
    )

    ordem_emissao = _ordem_emissao_pares_primeiro(len(tarefas), pares_lista, pares_reservados)
    blueprints: list[BlueprintExemploV7] = []
    for idx_tarefa in ordem_emissao:
        dec, aridade, topo = tarefas[idx_tarefa]
        pos = posicoes[idx_tarefa]
        par_info = pares_reservados.get(idx_tarefa)
        estilo, tem_pre, modo_rel, par_id, fam_id, origem, variante = _parametros_item_plano(
            papel=papel, idx_tarefa=idx_tarefa, aridade=aridade, pos=pos, par_info=par_info,
        )
        blueprints.append(
            _montar_blueprint_unico(
                papel=papel,
                idx_tarefa=idx_tarefa,
                decisao_idx=dec,
                aridade=aridade,
                topologia=topo,
                estilo=estilo,
                tem_preambulo=tem_pre,
                modo_relacao=modo_rel,
                par_minimo_id=par_id,
                familia_id=fam_id,
                origem_dado=origem,
                variante_template=variante,
                rng=random.Random(f"{seed}|{papel}|bp|{idx_tarefa}"),
                ancoras_manuais=ancoras_manuais,
                cursor_manual=_cursor_inicial_ancoras(
                    seed=seed, prefixo="bp", papel=papel, idx_tarefa=idx_tarefa,
                    rank_doc=pos.rank_doc, n_ancoras=len(ancoras_manuais),
                ),
                ano_referencia=ano_ref,
                par_reserva=par_info,
                taxa_arestas_reversas=taxa_arestas_reversas,
            ),
        )

    blueprints = _sanear_modo_relacao_implicita_ambiguo(blueprints)
    if validar_pares:
        problemas = auditar_pares_minimos(blueprints)
        if problemas:
            raise ValueError("invariantes de pares mínimos violadas: " + "; ".join(problemas[:10]))
    return blueprints


def _tarefas_auxiliares_de_plano(
    plano_papel: dict[str, Any],
    fator_escala: float,
    quantidade: int | None,
    rng: random.Random,
) -> list[tuple[str, int, str]]:
    """Escala o plano MILP; ``quantidade`` None ou 0 mantém todas as tarefas escaladas (compatibilidade)."""
    tarefas: list[tuple[str, int, str]] = []
    for aloc in plano_papel["alocacoes"]:
        qtd = int(aloc["v7_sintese"])
        if qtd <= 0:
            continue
        dec = _canonizar_decisao(str(aloc["decisao"]))
        n_esc = max(1, int(round(qtd * fator_escala)))
        for _ in range(n_esc):
            tarefas.append((dec, int(aloc["aridade"]), str(aloc["topologia"])))
    rng.shuffle(tarefas)
    return tarefas if (quantidade is None or quantidade == 0) else tarefas[:quantidade]


def _tarefas_auxiliares(
    *,
    quantidade: int | None,
    plano_papel: dict[str, Any] | None,
    fator_escala: float,
    rng: random.Random,
) -> list[tuple[str, int, str]]:
    if quantidade is not None and quantidade < 0:
        raise ValueError(f"quantidade não pode ser negativa: {quantidade}")
    if plano_papel is not None:
        return _tarefas_auxiliares_de_plano(plano_papel, fator_escala, quantidade, rng)
    if quantidade == 0:
        return []
    viabilidade = derivar_tabela_viabilidade_3d()
    combos = [(ar, top) for ar, topos in sorted(viabilidade.items()) for top in topos]
    grade = [
        (_DECISOES_ORDENADAS[idx % len(_DECISOES_ORDENADAS)], *combos[(idx // len(_DECISOES_ORDENADAS)) % len(combos)])
        for idx in range(len(_DECISOES_ORDENADAS) * len(combos))
    ]
    alvo = len(grade) if quantidade is None else quantidade
    if alvo >= len(grade):
        return [grade[i % len(grade)] for i in range(alvo)]
    rng.shuffle(grade)
    return grade[:alvo]


def gerar_blueprints_auxiliares(
    *,
    papel: str,
    quantidade: int | None,
    ancoras_manuais: list[AncoraDocumental] | None = None,
    plano_papel: dict[str, Any] | None = None,
    fator_escala: float = 0.25,
    taxa_arestas_reversas: float = 0.08,
    ano_referencia: int | None = None,
    seed: int = 20261121,
    fontes_json: Any | None = None,
    raiz: Any | None = None,
) -> list[BlueprintExemploV7]:
    """Gera blueprints auxiliares com IDs isolados (``bpaux_``), embaralhando antes de truncar."""
    _validar_modos_relacao()
    _validar_taxa("taxa_arestas_reversas", taxa_arestas_reversas)
    ano_ref = _resolver_ano_referencia(papel, ano_referencia)
    if ancoras_manuais is None:
        kwargs: dict[str, Any] = {}
        if fontes_json is not None:
            kwargs["fontes_json"] = fontes_json
        if raiz is not None:
            kwargs["raiz"] = raiz
        ancoras_manuais = particionar_paragrafos_manuais_por_papel(**kwargs).get(papel, [])
    tarefas = _tarefas_auxiliares(
        quantidade=quantidade,
        plano_papel=plano_papel,
        fator_escala=fator_escala,
        rng=random.Random(f"{seed}|aux|{papel}"),
    )
    _exigir_ancoras_se_documental(tarefas, ancoras_manuais, papel)
    posicoes = _calcular_posicoes(tarefas)
    saida: list[BlueprintExemploV7] = []
    for idx, (dec, aridade, topo) in enumerate(tarefas):
        pos = posicoes[idx]
        estilo = ESTILOS_SUPERFICIE[idx % len(ESTILOS_SUPERFICIE)]
        tem_preambulo = (idx % 7 == 0) and (estilo != _ESTILO_TELEGRAFICO)
        saida.append(
            _montar_blueprint_unico(
                papel=papel,
                idx_tarefa=idx,
                decisao_idx=dec,
                aridade=aridade,
                topologia=topo,
                estilo=estilo,
                tem_preambulo=tem_preambulo,
                modo_relacao=_modo_por_rank(pos.rank_modo) if aridade >= 2 else None,
                par_minimo_id=None,
                familia_id=f"fam_aux_{papel}_{idx:05d}",
                origem_dado="v7_auxiliar",
                variante_template=idx,
                rng=random.Random(f"{seed}|aux|{papel}|bp|{idx}"),
                ancoras_manuais=ancoras_manuais,
                cursor_manual=_cursor_inicial_ancoras(
                    seed=seed, prefixo="aux", papel=papel, idx_tarefa=idx,
                    rank_doc=pos.rank_doc, n_ancoras=len(ancoras_manuais),
                ),
                ano_referencia=ano_ref,
                prefixo_id="bpaux",
                prefixo_raiz="raiz_aux",
                taxa_arestas_reversas=taxa_arestas_reversas,
            ),
        )
    return _sanear_modo_relacao_implicita_ambiguo(saida)
