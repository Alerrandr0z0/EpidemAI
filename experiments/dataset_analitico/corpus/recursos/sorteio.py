"""Sorteio determinístico de combinações de slots e validadores por decisão K5."""

from __future__ import annotations

from collections import defaultdict
from datetime import date
import hashlib
import random
from typing import Any

from ..tempo_canonico import (
    ENVELOPES_TEMPORAIS_POR_PAPEL,
    PeriodoCanonico,
    inferir_inicio_periodo_texto,
    sortear_periodo_canonico,
)
from .agravos import (
    AGRAVOS_POR_NOME,
    AGRAVOS_SEM_BAIRRO_EXPORT,
    EXCLUSOES_METRICA_SUBGRUPO,
    GRANULARIDADES_BAIRRO,
    GRANULARIDADES_SEM_DENOMINADOR_POPULACIONAL,
    METRICAS_TAXA_POPULACIONAL,
    PERFIS_AGRAVOS,
    PerfilAgravo,
    SUBGRUPOS_CATALOGO,
    SUBGRUPOS_POR_TEXTO,
    SubgrupoCatalogo,
    _validar_parametros_basicos,
    _validar_vigencia_subgrupo,
    combinacao_executar_compativel,
)
from .ancoras_documentais import AncoraDocumental, _preencher_slots_documental
from .clarificacao_ood import (
    CATEGORIAS_OOD_POR_CODIGO,
    ESPECIFICACOES_INTENCAO_K5,
    MOTIVOS_CLARIFICAR_CATALOGO,
    PERIODOS_DISJUNTOS_POR_PAPEL,
    SLOTS_OBRIGATORIOS_EXECUTAR,
    TIPOS_AMBIGUIDADE_CLARIFICAR,
    _SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE,
    ContextoOperacional,
    categorias_ood_para_papel,
)
from .localidades import LocalidadeCatalogo, _estado_ibge_lazy, sortear_local_estratificado


def _extrair_inicio_periodo_slots(
    per_dict: Any,
    papel: str,
    *,
    periodo_texto: Any = None,
) -> date | None:
    """Extrai ``periodo_canonico.inicio`` (fail-loud se corrompido), texto de período ou ``env.fim``."""
    if per_dict is not None:
        if not isinstance(per_dict, dict):
            raise ValueError(f"periodo_canonico deve ser dict, recebido {type(per_dict).__name__}")
        ini_raw = per_dict.get("inicio")
        if ini_raw is not None:
            try:
                return date.fromisoformat(str(ini_raw))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"periodo_canonico.inicio inválido: {ini_raw!r}") from exc
    if isinstance(periodo_texto, str) and periodo_texto.strip():
        inferido = inferir_inicio_periodo_texto(periodo_texto)
        if inferido is not None:
            return inferido
    env = ENVELOPES_TEMPORAIS_POR_PAPEL.get(papel)
    return env.fim if env is not None else None


def _resolver_local_papel(
    papel: str,
    local_forcado: str | None,
    rng: random.Random,
    *,
    agravo: str | None = None,
) -> LocalidadeCatalogo:
    permitir_bairro = agravo not in AGRAVOS_SEM_BAIRRO_EXPORT
    if local_forcado is not None:
        por_nome = _estado_ibge_lazy()["por_nome_e_papel"][papel]
        loc = por_nome.get(local_forcado)
        if loc is not None:
            if permitir_bairro or loc.granularidade not in GRANULARIDADES_BAIRRO:
                return loc
            if loc.municipio_pai and loc.municipio_pai in por_nome:
                return por_nome[loc.municipio_pai]
    return sortear_local_estratificado(papel, rng, permitir_bairro=permitir_bairro)


def _resolver_periodo_para_slot(
    papel: str,
    periodo_forcado: str | None,
    periodo_canonico_forcado: PeriodoCanonico | None,
    rng: random.Random,
) -> tuple[str, str, dict[str, str] | None]:
    env = ENVELOPES_TEMPORAIS_POR_PAPEL[papel]
    if periodo_canonico_forcado is not None:
        return (
            periodo_canonico_forcado.texto,
            periodo_canonico_forcado.data_referencia.isoformat(),
            periodo_canonico_forcado.para_dict(),
        )
    if periodo_forcado is not None and periodo_forcado in PERIODOS_DISJUNTOS_POR_PAPEL[papel]:
        return periodo_forcado, env.data_referencia.isoformat(), None
    per_can = sortear_periodo_canonico(papel, rng)
    return per_can.texto, per_can.data_referencia.isoformat(), per_can.para_dict()


def _sortear_subgrupo_dois_estagios(
    agravo: str,
    metrica: str,
    gran_local: str | None,
    rng: random.Random,
    *,
    inicio_periodo: date | None = None,
    apenas_camada_comum: bool = False,
) -> str | None:
    por_dim: dict[str, list[SubgrupoCatalogo]] = defaultdict(list)
    for sg in SUBGRUPOS_CATALOGO:
        if apenas_camada_comum and sg.camada != "A_comum":
            continue
        if agravo not in sg.escopo_agravos:
            continue
        ok, _ = combinacao_executar_compativel(
            agravo,
            metrica,
            subgrupo=sg.texto,
            granularidade_local=gran_local,
            inicio_periodo=inicio_periodo,
        )
        if ok:
            por_dim[sg.dimensao].append(sg)
    if not por_dim:
        return None
    dims = sorted(por_dim)
    estado_rng = rng.getstate()[1][0]
    semente_local = hashlib.blake2b(
        f"{agravo}|{metrica}|{gran_local or ''}|{inicio_periodo or ''}|{estado_rng}".encode("utf-8"),
        digest_size=8,
    ).digest()
    rng_local = random.Random(int.from_bytes(semente_local, "big"))
    dim_escolhida = rng_local.choice(dims)
    return rng_local.choice(por_dim[dim_escolhida]).texto


def _escolher_metrica_subgrupo_compat(
    perfil: PerfilAgravo,
    gran_local: str | None,
    incluir_subgrupo: bool,
    rng: random.Random,
    *,
    metrica_forcada: str | None = None,
    inicio_periodo: date | None = None,
    apenas_camada_comum: bool = False,
) -> tuple[str, str | None]:
    mets = [
        m for m in perfil.metricas_compativeis
        if combinacao_executar_compativel(
            perfil.nome, m, granularidade_local=gran_local, inicio_periodo=inicio_periodo,
        )[0]
    ]
    if not mets:
        raise ValueError(f"nenhuma métrica compatível para agravo={perfil.nome!r}, granularidade={gran_local!r}")
    if metrica_forcada is not None and metrica_forcada in mets:
        mets = [metrica_forcada]
    if not incluir_subgrupo:
        return rng.choice(mets), None
    mets_com_sub = [
        m
        for m in mets
        if any(
            (not apenas_camada_comum or SUBGRUPOS_POR_TEXTO[s].camada == "A_comum")
            and combinacao_executar_compativel(
                perfil.nome, m, subgrupo=s, granularidade_local=gran_local, inicio_periodo=inicio_periodo,
            )[0]
            for s in perfil.subgrupos_compativeis
        )
    ]
    met = rng.choice(mets_com_sub or mets)
    sub = _sortear_subgrupo_dois_estagios(
        perfil.nome,
        met,
        gran_local,
        rng,
        inicio_periodo=inicio_periodo,
        apenas_camada_comum=apenas_camada_comum,
    )
    if sub is None:
        raise ValueError(
            f"nenhum subgrupo compatível para agravo={perfil.nome!r}, metrica={met!r}, "
            f"granularidade={gran_local!r}, inicio_periodo={inicio_periodo}",
        )
    return met, sub


def _preencher_slots_executar(
    *,
    papel: str,
    perfil: PerfilAgravo,
    densidade: str,
    rng: random.Random,
    local_forcado: str | None = None,
    periodo_forcado: str | None = None,
    periodo_canonico_forcado: PeriodoCanonico | None = None,
    metrica_forcada: str | None = None,
) -> dict[str, Any]:
    loc = _resolver_local_papel(papel, local_forcado, rng, agravo=perfil.nome)
    per_txt, data_ref_iso, per_dict = _resolver_periodo_para_slot(
        papel, periodo_forcado, periodo_canonico_forcado, rng,
    )
    incluir_local = densidade in {"media", "completa", "eliptica_historico"}
    gran_local = loc.granularidade if incluir_local else None
    ini_data = _extrair_inicio_periodo_slots(per_dict, papel, periodo_texto=per_txt)
    met, sub = _escolher_metrica_subgrupo_compat(
        perfil,
        gran_local,
        densidade == "completa",
        rng,
        metrica_forcada=metrica_forcada,
        inicio_periodo=ini_data,
    )
    cenario_loc = loc.uf if incluir_local else "nacional"
    slots: dict[str, Any] = {
        "decisao": "executar",
        "densidade_slots": densidade,
        "agravo": perfil.nome,
        "metrica": met,
        "periodo": per_txt,
        "data_referencia": data_ref_iso,
        "cenario_canonico_id": f"exec|{perfil.nome}|{cenario_loc}",
    }
    if per_dict is not None:
        slots["periodo_canonico"] = per_dict
    if incluir_local:
        slots["local"] = loc.nome
        slots["uf_local"] = loc.uf
        slots["granularidade_local"] = loc.granularidade
    if sub is not None:
        slots["subgrupo"] = sub
    return slots


def _preencher_slots_clarificar(
    *,
    papel: str,
    perfil: PerfilAgravo,
    densidade: str,
    rng: random.Random,
    local_forcado: str | None = None,
    periodo_forcado: str | None = None,
    periodo_canonico_forcado: PeriodoCanonico | None = None,
    metrica_forcada: str | None = None,
    slots_bloqueados_clarificar: set[str] | None = None,
) -> dict[str, Any]:
    slots_exec = _SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE[densidade]
    motivos_elig = [m for m in MOTIVOS_CLARIFICAR_CATALOGO if m.slot_alvo in slots_exec]
    if slots_bloqueados_clarificar:
        filtrados = [m for m in motivos_elig if m.slot_alvo not in slots_bloqueados_clarificar]
        if filtrados:
            motivos_elig = filtrados
    mot = rng.choice(motivos_elig)
    loc = _resolver_local_papel(papel, local_forcado, rng, agravo=perfil.nome)
    per_txt, data_ref_iso, per_dict = _resolver_periodo_para_slot(
        papel, periodo_forcado, periodo_canonico_forcado, rng,
    )
    gran_eff = loc.granularidade if ("local" in slots_exec and mot.slot_alvo != "local") else None
    per_vigencia = None if mot.slot_alvo == "periodo" else per_dict
    per_texto_vig = None if mot.slot_alvo == "periodo" else per_txt
    ini_data_clar = _extrair_inicio_periodo_slots(per_vigencia, papel, periodo_texto=per_texto_vig)
    precisa_sub = densidade == "completa" and mot.slot_alvo != "subgrupo"
    met, sub = _escolher_metrica_subgrupo_compat(
        perfil,
        gran_eff,
        precisa_sub,
        rng,
        metrica_forcada=metrica_forcada,
        inicio_periodo=ini_data_clar,
        apenas_camada_comum=(mot.slot_alvo == "agravo"),
    )
    valores_candidatos: dict[str, Any] = {
        "agravo": perfil.nome,
        "metrica": met,
        "local": loc.nome,
        "periodo": per_txt,
        "subgrupo": sub,
    }
    slots: dict[str, Any] = {
        "decisao": "clarificar",
        "densidade_slots": densidade,
        "tipo_ambiguidade": mot.tipo_ambiguidade,
        "motivo_ambiguo": mot.codigo,
        "slot_ausente_ou_ambiguo": mot.slot_alvo,
        "descricao_motivo": mot.descricao,
        "data_referencia": data_ref_iso,
        "cenario_canonico_id": f"clar|{mot.tipo_ambiguidade}|{mot.codigo}",
    }
    if mot.tipo_ambiguidade != "ausencia_slot":
        slots["leituras_possiveis"] = list(mot.leituras_possiveis)
        slots["n_interpretacoes"] = len(mot.leituras_possiveis)
    conhecidos: list[str] = []
    for nome_slot in slots_exec:
        if nome_slot != mot.slot_alvo:
            slots[nome_slot] = valores_candidatos[nome_slot]
            if nome_slot == "local":
                slots["granularidade_local"] = loc.granularidade
            elif nome_slot == "periodo" and per_dict is not None:
                slots["periodo_canonico"] = per_dict
            conhecidos.append(nome_slot)
    slots["slots_conhecidos"] = conhecidos
    return slots


def _preencher_slots_ood(
    *,
    papel: str,
    decisao: str,
    perfil: PerfilAgravo,
    densidade: str,
    ano_referencia: int | None,
    rng: random.Random,
    local_forcado: str | None = None,
    exigir_agravo_ood: bool = False,
    motivos_ood_excluidos: set[str] | None = None,
    motivos_ood_proibidos: set[str] | None = None,
) -> dict[str, Any]:
    cats = categorias_ood_para_papel(papel, decisao)
    if motivos_ood_proibidos:
        cats_filtradas = tuple(c for c in cats if c.codigo not in motivos_ood_proibidos)
        if cats_filtradas:
            cats = cats_filtradas
    if exigir_agravo_ood:
        cats_ag = tuple(c for c in cats if c.requer_agravo)
        if cats_ag:
            cats = cats_ag
    if motivos_ood_excluidos:
        cats_livres = tuple(c for c in cats if c.codigo not in motivos_ood_excluidos)
        if cats_livres:
            cats = cats_livres
    cat = rng.choice(cats)
    data_ref = ENVELOPES_TEMPORAIS_POR_PAPEL[papel].data_referencia
    ano_eff = ano_referencia if ano_referencia is not None else data_ref.year
    chave_motivo = "motivo_impossivel" if decisao == "nao_respondível" else "motivo_fora_escopo"
    slots: dict[str, Any] = {
        "decisao": decisao,
        "densidade_slots": densidade,
        chave_motivo: cat.codigo,
        "familia_ood": cat.familia_ood,
        "distancia_ood": cat.distancia_ood,
        "descricao_motivo": cat.renderizar_descricao(ano_eff),
        "ano_referencia": ano_eff,
        "data_referencia": data_ref.isoformat(),
        "cenario_canonico_id": f"ood|{cat.distancia_ood}|{cat.familia_ood}|{cat.codigo}",
    }
    if cat.requer_agravo:
        slots["agravo"] = perfil.nome
    if decisao == "nao_respondível" and densidade == "completa":
        loc = _resolver_local_papel(papel, local_forcado, rng, agravo=(perfil.nome if cat.requer_agravo else None))
        slots["local"] = loc.nome
        slots["granularidade_local"] = loc.granularidade
    return slots


def _validar_intencao_k5(slots: dict[str, Any], decisao: str) -> None:
    spec = ESPECIFICACOES_INTENCAO_K5[decisao]
    for atr in spec.atributos_obrigatorios:
        if atr not in slots or slots[atr] is None:
            raise ValueError(f"atributo obrigatório ausente para {decisao}: {atr!r}")
    for atr in spec.atributos_proibidos:
        if atr in slots and slots[atr] is not None:
            raise ValueError(f"atributo proibido para {decisao}: {atr!r}")


def _validar_slots_documental(slots: dict[str, Any], papel: str) -> None:
    anc = slots.get("ancora_manual")
    if not isinstance(anc, dict) or not anc.get("ancora_id"):
        raise ValueError("blueprint documental sem âncora documental tipada")
    if anc.get("papel_destino") != papel:
        raise ValueError(
            f"âncora documental alocada em {anc.get('papel_destino')!r} usada em {papel!r}",
        )


def _validar_slots_executar(slots: dict[str, Any], papel: str) -> None:
    sub = slots.get("subgrupo")
    gran = slots.get("granularidade_local")
    ini_p = _extrair_inicio_periodo_slots(
        slots.get("periodo_canonico"),
        papel,
        periodo_texto=slots.get("periodo"),
    )
    ok, motivo = combinacao_executar_compativel(
        str(slots.get("agravo", "")),
        str(slots.get("metrica", "")),
        subgrupo=(str(sub) if sub is not None else None),
        granularidade_local=(str(gran) if gran is not None else None),
        inicio_periodo=ini_p,
    )
    if not ok:
        raise ValueError(motivo or "combinação inválida em executar")


def _validar_subgrupo_em_clarificar(slots: dict[str, Any], papel: str) -> None:
    sub = slots.get("subgrupo")
    if sub is None:
        return
    sub_str = str(sub)
    sg = SUBGRUPOS_POR_TEXTO.get(sub_str)
    if sg is None:
        raise ValueError(f"subgrupo desconhecido em clarificar: {sub_str!r}")
    if slots.get("slot_ausente_ou_ambiguo") == "agravo" and sg.camada != "A_comum":
        raise ValueError(
            f"subgrupo {sub_str!r} da camada {sg.camada!r} incompatível com agravo omitido/ambíguo em clarificar",
        )
    ini_p = _extrair_inicio_periodo_slots(
        slots.get("periodo_canonico"),
        papel,
        periodo_texto=slots.get("periodo"),
    )
    erro_vig = _validar_vigencia_subgrupo(sg, ini_p)
    if erro_vig is not None:
        raise ValueError(erro_vig)
    agravo = slots.get("agravo")
    if agravo is not None and str(agravo) not in sg.escopo_agravos:
        raise ValueError(f"subgrupo {sub_str!r} incompatível com agravo {agravo!r} em clarificar")
    metrica = slots.get("metrica")
    if metrica is not None:
        met_str = str(metrica)
        if met_str in sg.bloqueia_metricas or sub_str in EXCLUSOES_METRICA_SUBGRUPO.get(met_str, frozenset()):
            raise ValueError(f"redundância métrica×subgrupo em clarificar: {met_str!r} com {sub_str!r}")
        if met_str == "distribuição por faixa etária" and sg.faixa_etaria_estreita:
            raise ValueError(f"redundância distribuição etária×faixa estreita em clarificar: {sub_str!r}")
        if met_str in METRICAS_TAXA_POPULACIONAL and not sg.tem_denominador_populacional:
            raise ValueError(f"taxa {met_str!r} sem denominador populacional para subgrupo {sub_str!r} em clarificar")


def _validar_local_em_clarificar(slots: dict[str, Any]) -> None:
    agravo = slots.get("agravo")
    gran = slots.get("granularidade_local")
    metrica = slots.get("metrica")
    if gran in GRANULARIDADES_SEM_DENOMINADOR_POPULACIONAL and metrica in METRICAS_TAXA_POPULACIONAL:
        raise ValueError(f"taxa populacional {metrica!r} sem denominador em {gran!r} em clarificar")
    if agravo is not None and str(agravo) in AGRAVOS_SEM_BAIRRO_EXPORT and gran in GRANULARIDADES_BAIRRO:
        raise ValueError(
            f"granularidade {gran!r} indisponível no export de {agravo!r} em clarificar (sem NM_BAIRRO)",
        )


def _validar_slots_clarificar(slots: dict[str, Any], densidade: str, papel: str) -> None:
    tipo = str(slots.get("tipo_ambiguidade", ""))
    if tipo not in TIPOS_AMBIGUIDADE_CLARIFICAR:
        raise ValueError(f"tipo_ambiguidade inválido em clarificar: {tipo!r}")
    slots_exec = set(_SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE[densidade])
    ausente = str(slots.get("slot_ausente_ou_ambiguo", ""))
    if ausente not in slots_exec:
        raise ValueError(f"slot_ausente_ou_ambiguo {ausente!r} não é exercido em executar/{densidade}")
    if ausente in slots and slots[ausente] is not None:
        raise ValueError(f"clarificar preencheu o próprio atributo ausente/ambíguo: {ausente!r}")
    _validar_subgrupo_em_clarificar(slots, papel)
    _validar_local_em_clarificar(slots)
    if slots.get("agravo") is not None and slots.get("metrica") is not None:
        sub_c = slots.get("subgrupo")
        gran_c = slots.get("granularidade_local")
        ini_c = _extrair_inicio_periodo_slots(
            slots.get("periodo_canonico"),
            papel,
            periodo_texto=slots.get("periodo"),
        )
        ok_c, mot_c = combinacao_executar_compativel(
            str(slots["agravo"]),
            str(slots["metrica"]),
            subgrupo=(str(sub_c) if sub_c is not None else None),
            granularidade_local=(str(gran_c) if gran_c is not None else None),
            inicio_periodo=ini_c,
        )
        if not ok_c:
            raise ValueError(mot_c or "combinação incompatível em clarificar")
    conjuntos_exec_todos = {frozenset(v) for v in _SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE.values()}
    preenchidos_ent = frozenset(
        k for k in ("agravo", "metrica", "local", "periodo", "subgrupo") if slots.get(k) is not None
    )
    if tipo == "ausencia_slot":
        if ausente not in SLOTS_OBRIGATORIOS_EXECUTAR:
            raise ValueError(f"ausencia_slot não pode omitir apenas slot defaultável: {ausente!r}")
        if preenchidos_ent in conjuntos_exec_todos:
            raise ValueError(f"clarificar/ausencia_slot colide com executar entre densidades: {sorted(preenchidos_ent)}")
        if "n_interpretacoes" in slots and slots["n_interpretacoes"] is not None:
            raise ValueError("n_interpretacoes só é permitido fora de ausencia_slot")
        return
    leituras = slots.get("leituras_possiveis")
    unicas = {str(x).strip() for x in leituras} if isinstance(leituras, (list, tuple)) else set()
    if not isinstance(leituras, (list, tuple)) or len(unicas) < 2 or "" in unicas:
        raise ValueError("clarificar não-ausência exige >= 2 leituras_possiveis distintas")
    n_int = int(slots.get("n_interpretacoes", 0))
    if n_int < 2 or n_int != len(leituras):
        raise ValueError("n_interpretacoes inconsistente com leituras_possiveis")


def _validar_slots_ood(slots: dict[str, Any], decisao: str, papel: str, ano_eff: int) -> None:
    chave_mot = "motivo_impossivel" if decisao == "nao_respondível" else "motivo_fora_escopo"
    cod = str(slots.get(chave_mot, ""))
    cat = CATEGORIAS_OOD_POR_CODIGO.get(cod)
    if cat is None or cat.decisao_alvo != decisao or papel not in cat.papeis_autorizados:
        raise ValueError(f"categoria OOD inválida para papel={papel!r}, decisao={decisao!r}: {cod!r}")
    if int(slots.get("ano_referencia", ano_eff)) != ano_eff:
        raise ValueError("ano_referencia inconsistente no slot OOD")


class ValidadoresRecursos:
    """Validadores semânticos estritos para garantir consistência antes da realização LLM."""

    @staticmethod
    def validar_slots_semantica(slots: dict[str, Any], *, papel: str, ano_referencia: int | None = None) -> None:
        decisao = str(slots.get("decisao", ""))
        densidade = str(slots.get("densidade_slots", ""))
        _validar_parametros_basicos(papel, decisao, densidade)
        _validar_intencao_k5(slots, decisao)
        ano_eff = ano_referencia if ano_referencia is not None else ENVELOPES_TEMPORAIS_POR_PAPEL[papel].data_referencia.year

        if decisao == "documental":
            _validar_slots_documental(slots, papel)
        elif decisao == "executar":
            _validar_slots_executar(slots, papel)
        elif decisao == "clarificar":
            _validar_slots_clarificar(slots, densidade, papel)
        else:
            _validar_slots_ood(slots, decisao, papel, ano_eff)

    @staticmethod
    def construir_contexto_operacional(
        slots: dict[str, Any],
        *,
        papel: str,
        ano_referencia: int | None = None,
    ) -> ContextoOperacional:
        ValidadoresRecursos.validar_slots_semantica(slots, papel=papel, ano_referencia=ano_referencia)
        ano_eff = ano_referencia if ano_referencia is not None else ENVELOPES_TEMPORAIS_POR_PAPEL[papel].data_referencia.year
        conhecidos = tuple(
            k for k in ("agravo", "metrica", "local", "periodo", "subgrupo", "tema_documental") if k in slots
        )
        return ContextoOperacional(
            papel=papel,
            cenario_canonico_id=str(slots.get("cenario_canonico_id", slots["decisao"])),
            ano_referencia=ano_eff,
            slots_conhecidos=tuple(slots.get("slots_conhecidos", conhecidos)),
            slot_ausente_ou_ambiguo=slots.get("slot_ausente_ou_ambiguo"),
        )


def sortear_combinacao_slots(
    *,
    papel: str,
    decisao: str,
    densidade: str,
    rng: random.Random,
    ancoras_manuais: list[AncoraDocumental],
    cursor_manual: int,
    ano_referencia: int | None = None,
    agravo_forcado: str | None = None,
    local_forcado: str | None = None,
    periodo_forcado: str | None = None,
    periodo_canonico_forcado: PeriodoCanonico | None = None,
    metrica_forcada: str | None = None,
    no_conectado_dag: bool = False,
    slots_bloqueados_clarificar: set[str] | None = None,
    ancoras_excluidas: set[str] | None = None,
    motivos_ood_excluidos: set[str] | None = None,
    motivos_ood_proibidos: set[str] | None = None,
) -> tuple[dict[str, Any], int]:
    """Gera e valida combinação semanticamente coerente de slots conforme contratos K5 / ADR-007."""
    _validar_parametros_basicos(papel, decisao, densidade)
    if decisao == "documental":
        slots, novo_cursor = _preencher_slots_documental(
            ancoras_manuais=ancoras_manuais,
            cursor_manual=cursor_manual,
            agravo_forcado=agravo_forcado,
            densidade=densidade,
            rng=rng,
            exigir_agravo_vinculado=no_conectado_dag,
            ancoras_excluidas=ancoras_excluidas,
        )
    else:
        perfil = AGRAVOS_POR_NOME[agravo_forcado] if agravo_forcado in AGRAVOS_POR_NOME else rng.choice(PERFIS_AGRAVOS)
        novo_cursor = cursor_manual
        if decisao == "executar":
            slots = _preencher_slots_executar(
                papel=papel,
                perfil=perfil,
                densidade=densidade,
                rng=rng,
                local_forcado=local_forcado,
                periodo_forcado=periodo_forcado,
                periodo_canonico_forcado=periodo_canonico_forcado,
                metrica_forcada=metrica_forcada,
            )
        elif decisao == "clarificar":
            slots = _preencher_slots_clarificar(
                papel=papel,
                perfil=perfil,
                densidade=densidade,
                rng=rng,
                local_forcado=local_forcado,
                periodo_forcado=periodo_forcado,
                periodo_canonico_forcado=periodo_canonico_forcado,
                metrica_forcada=metrica_forcada,
                slots_bloqueados_clarificar=slots_bloqueados_clarificar,
            )
        else:
            slots = _preencher_slots_ood(
                papel=papel,
                decisao=decisao,
                perfil=perfil,
                densidade=densidade,
                ano_referencia=ano_referencia,
                rng=rng,
                local_forcado=local_forcado,
                exigir_agravo_ood=no_conectado_dag,
                motivos_ood_excluidos=motivos_ood_excluidos,
                motivos_ood_proibidos=motivos_ood_proibidos,
            )

    ValidadoresRecursos.validar_slots_semantica(slots, papel=papel, ano_referencia=ano_referencia)
    return slots, novo_cursor
