"""Particionamento disjunto por família temática e seleção de âncoras documentais 2024."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
from pathlib import Path
import random
import re
from typing import Any

from ..acervo_documental import (
    auditar_filtragem_acervo_2024,
    carregar_paragrafos_acervo_2024,
    classificar_elegibilidade_bloco,
)
from .agravos import (
    PAPEIS_OFICIAIS_RECURSOS,
    PERFIS_AGRAVOS,
    PESOS_PARTICIONAMENTO_PADRAO,
)


@dataclass(frozen=True)
class AncoraDocumental:
    """Bloco normativo real dos manuais 2024 com família temática e agravos compatíveis."""

    ancora_id: str
    idx_paragrafo: int
    fonte_id: str
    sha256_fonte: str
    secao: str
    secao_canonica: str
    familia_documental: str
    agravos_compativeis: tuple[str, ...]
    tema_documental: str
    linha_inicio: int
    texto: str
    papel_destino: str = ""


AncoraManualDisjunta = AncoraDocumental


_RE_CABECALHO_NAO_MODELADO = re.compile(
    r"\b(?:"
    r"hepatite\s+[cde]|"
    r"meningites?\s+vira(?:l|is)|"
    r"meningite\s+por\s+outras\s+etiologias|"
    r"meningite\s+(?:pneumoc[oó]cica|por\s+haemophilus|criptoc[oó]cica|tuberculosa)|"
    r"s[ií]filis|hiv|aids|pvha|histoplasmose|criptococose|varicela|herpes|caxumba|"
    r"raiva|t[eé]tano|difteria|botulismo|c[oó]lera|chagas|leishmaniose|esquistossomose|"
    r"febre\s+tif[oó]ide|febre\s+maculosa|hantavirose|peste|poliomielite|rotavirose|"
    r"toxoplasmose|mpox|esporotricose|paracoccidioidomicose|brucelose|tracoma|hpv|"
    r"gonorreia|clam[ií]dia|pe[cç]onhent\w*"
    r")\b",
    flags=re.IGNORECASE,
)
_RE_SECAO_DIFERENCIAL = re.compile(r"\b(?:diagn[oó]stico\s+)?diferencial\b", flags=re.IGNORECASE)
_RE_CABECALHO_VETORIAL = re.compile(
    r"\b(?:entomol[oó]gic\w*|epizoot\w*|primatas?\s+n[aã]o\s+human\w*|vetorial|vetores?)\b",
    flags=re.IGNORECASE,
)


def _identificar_agravos_compativeis(secao: str, capitulo: str, texto: str) -> tuple[str, ...]:
    cabecalho = f"{capitulo} {secao}".lower()
    if _RE_CABECALHO_NAO_MODELADO.search(cabecalho):
        return ()
    casados_cab = [
        p.nome
        for p in PERFIS_AGRAVOS
        if any(re.search(rf"\b{re.escape(al)}\b", cabecalho) for al in p.aliases_ancoragem_documental)
    ]
    if casados_cab:
        return tuple(casados_cab)
    if _RE_SECAO_DIFERENCIAL.search(secao):
        return ()
    somente_vetorial = bool(_RE_CABECALHO_VETORIAL.search(cabecalho))
    baixo = texto.lower()
    casados_txt = [
        p.nome
        for p in PERFIS_AGRAVOS
        if (not somente_vetorial or p.grupo_sindromico in {"arbovirose", "zoonose"})
        and any(re.search(rf"\b{re.escape(al)}\b", baixo) for al in p.aliases_ancoragem_documental)
    ]
    return tuple(casados_txt)


def _hash_texto_normalizado(texto: str) -> str:
    sem_pont = re.sub(r"[^\w\s]", "", texto.lower())
    colapsado = re.sub(r"\s+", " ", sem_pont).strip()
    return hashlib.sha256(colapsado.encode("utf-8")).hexdigest()[:16]


def _agrupar_blocos_por_familia(
    brutos: list[dict[str, Any]],
    *,
    min_chars: int,
) -> dict[str, list[tuple[int, dict[str, Any]]]]:
    vistos_conteudo: set[str] = set()
    por_familia: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, b in enumerate(brutos):
        txt = str(b["texto"]).strip()
        ok, _ = classificar_elegibilidade_bloco(txt, min_chars=min_chars)
        if not ok:
            continue
        aid = str(b["ancora_id"])
        txt_hash = _hash_texto_normalizado(txt)
        if aid in vistos_conteudo or txt_hash in vistos_conteudo:
            continue
        vistos_conteudo.add(aid)
        vistos_conteudo.add(txt_hash)
        fam_doc = str(b.get("familia_documental") or f"{b['fonte_id']}|{idx}")
        por_familia.setdefault(fam_doc, []).append((idx, b))
    return por_familia


def _construir_ancora_de_bloco(
    idx: int,
    b: dict[str, Any],
    *,
    papel_destino: str,
) -> AncoraDocumental:
    txt = str(b["texto"]).strip()
    secao = str(b.get("secao") or b["fonte_id"])
    capitulo = str(b.get("capitulo") or secao)
    fam_doc = str(b.get("familia_documental") or f"{b['fonte_id']}|{idx}")
    return AncoraDocumental(
        ancora_id=str(b["ancora_id"]),
        idx_paragrafo=idx,
        fonte_id=str(b["fonte_id"]),
        sha256_fonte=str(b["sha256_fonte"]),
        secao=secao,
        secao_canonica=str(b["secao_canonica"]),
        familia_documental=fam_doc,
        agravos_compativeis=_identificar_agravos_compativeis(secao, capitulo, txt),
        tema_documental=secao,
        linha_inicio=int(b["linha_inicio"]),
        texto=txt,
        papel_destino=papel_destino,
    )


def particionar_paragrafos_manuais_por_papel(
    *,
    fontes_json: Path = Path("data/dataset_analitico/nlu_unificado/v7/fontes.json"),
    raiz: Path = Path("."),
    papeis: tuple[str, ...] = PAPEIS_OFICIAIS_RECURSOS,
    pesos_papeis: dict[str, int] | None = None,
    min_chars: int = 120,
    seed: int = 20261121,
) -> dict[str, list[AncoraDocumental]]:
    """Particiona blocos dos 4 manuais 2024 por ``familia_documental`` com alocação estratificada proporcional."""
    for p in papeis:
        if p not in PAPEIS_OFICIAIS_RECURSOS:
            raise ValueError(f"papel inválido para particionamento documental: {p!r}")

    pesos = pesos_papeis or PESOS_PARTICIONAMENTO_PADRAO
    soma_pesos = sum(int(pesos.get(p, 10)) for p in papeis)
    if soma_pesos <= 0:
        raise ValueError("soma de pesos de particionamento deve ser positiva")

    brutos = carregar_paragrafos_acervo_2024(fontes_json, raiz)
    por_familia = _agrupar_blocos_por_familia(brutos, min_chars=min_chars)
    familias_ord = sorted(
        por_familia,
        key=lambda f: hashlib.blake2b(f"{seed}|{f}".encode("utf-8"), digest_size=8).digest(),
    )

    por_papel: dict[str, list[AncoraDocumental]] = {p: [] for p in papeis}
    contagens: dict[str, int] = {p: 0 for p in papeis}
    total_alocado = 0
    for fam in familias_ord:
        itens_fam = por_familia[fam]
        proj = max(1, total_alocado + len(itens_fam))
        dest = max(
            papeis,
            key=lambda p: ((int(pesos.get(p, 10)) / soma_pesos) * proj) - contagens[p],
        )
        for idx, b in itens_fam:
            por_papel[dest].append(_construir_ancora_de_bloco(idx, b, papel_destino=dest))
        contagens[dest] += len(itens_fam)
        total_alocado += len(itens_fam)

    rng = random.Random(seed)
    for lista in por_papel.values():
        rng.shuffle(lista)
    return por_papel


def auditar_particionamento_manuais(
    *,
    fontes_json: Path = Path("data/dataset_analitico/nlu_unificado/v7/fontes.json"),
    raiz: Path = Path("."),
    pesos_papeis: dict[str, int] | None = None,
    min_chars: int = 120,
) -> dict[str, Any]:
    """Audita filtragem do acervo e disjunção de famílias documentais entre papéis."""
    aud_filtro = auditar_filtragem_acervo_2024(fontes_json, raiz, min_chars=min_chars)
    por_papel = particionar_paragrafos_manuais_por_papel(
        fontes_json=fontes_json, raiz=raiz, pesos_papeis=pesos_papeis, min_chars=min_chars,
    )
    fams_vistas: dict[str, str] = {}
    sobreposicoes = 0
    resumo_papeis = {}
    for papel, lista in por_papel.items():
        fams = {a.familia_documental for a in lista}
        for fam in fams:
            if fam in fams_vistas and fams_vistas[fam] != papel:
                sobreposicoes += 1
            fams_vistas[fam] = papel
        resumo_papeis[papel] = {
            "blocos": len(lista),
            "familias_documentais": len(fams),
            "com_agravo_vinculado": sum(1 for a in lista if a.agravos_compativeis),
        }
    return {
        "acervo": aud_filtro,
        "por_papel": resumo_papeis,
        "sobreposicoes_familia_entre_papeis": sobreposicoes,
    }


def _buscar_ancora_por_filtro(
    ancoras_manuais: list[AncoraDocumental],
    cursor_manual: int,
    predicado: Callable[[AncoraDocumental], bool],
) -> tuple[AncoraDocumental, int] | None:
    n = len(ancoras_manuais)
    for passo in range(n):
        pos = (cursor_manual + passo) % n
        cand = ancoras_manuais[pos]
        if predicado(cand):
            return cand, pos + 1
    return None


def _selecionar_ancora_compativel(
    ancoras_manuais: list[AncoraDocumental],
    cursor_manual: int,
    agravo_forcado: str | None,
    *,
    exigir_agravo_vinculado: bool = False,
    ancoras_excluidas: set[str] | None = None,
) -> tuple[AncoraDocumental, int]:
    if not ancoras_manuais:
        raise ValueError("decisão 'documental' exige lista não vazia de âncoras documentais")
    excl = ancoras_excluidas or set()
    predicados: list[Callable[[AncoraDocumental], bool]] = []
    if agravo_forcado is not None:
        if excl:
            predicados.append(lambda c, ag=agravo_forcado: ag in c.agravos_compativeis and c.ancora_id not in excl)
        predicados.append(lambda c, ag=agravo_forcado: ag in c.agravos_compativeis)
    elif exigir_agravo_vinculado:
        if excl:
            predicados.append(lambda c: bool(c.agravos_compativeis) and c.ancora_id not in excl)
        predicados.append(lambda c: bool(c.agravos_compativeis))
    elif excl:
        predicados.append(lambda c: c.ancora_id not in excl)

    for pred in predicados:
        achado = _buscar_ancora_por_filtro(ancoras_manuais, cursor_manual, pred)
        if achado is not None:
            return achado
    ancora = ancoras_manuais[cursor_manual % len(ancoras_manuais)]
    return ancora, cursor_manual + 1


def _truncar_trecho_referencia(texto: str, max_chars: int = 1200) -> str:
    limpo = " ".join(texto.split())
    if len(limpo) <= max_chars:
        return limpo
    recorte = limpo[:max_chars]
    for sep in (". ", "; ", ": "):
        pos = recorte.rfind(sep)
        if pos >= max_chars // 2:
            return recorte[: pos + 1].strip()
    esp = recorte.rfind(" ")
    if esp >= max_chars // 2:
        return recorte[:esp].strip()
    return recorte.strip()


def _preencher_slots_documental(
    *,
    ancoras_manuais: list[AncoraDocumental],
    cursor_manual: int,
    agravo_forcado: str | None,
    densidade: str,
    rng: random.Random,
    exigir_agravo_vinculado: bool = False,
    ancoras_excluidas: set[str] | None = None,
) -> tuple[dict[str, Any], int]:
    ancora, novo_cursor = _selecionar_ancora_compativel(
        ancoras_manuais,
        cursor_manual,
        agravo_forcado,
        exigir_agravo_vinculado=exigir_agravo_vinculado,
        ancoras_excluidas=ancoras_excluidas,
    )
    agravo_sel: str | None = None
    if agravo_forcado is not None and agravo_forcado in ancora.agravos_compativeis:
        agravo_sel = agravo_forcado
    elif ancora.agravos_compativeis:
        agravo_sel = rng.choice(ancora.agravos_compativeis)

    slots: dict[str, Any] = {
        "decisao": "documental",
        "densidade_slots": densidade,
        "ancora_manual": {
            "ancora_id": ancora.ancora_id,
            "idx_paragrafo": ancora.idx_paragrafo,
            "fonte_id": ancora.fonte_id,
            "sha256_fonte": ancora.sha256_fonte,
            "secao": ancora.secao,
            "familia_documental": ancora.familia_documental,
            "papel_destino": ancora.papel_destino,
            "linha_inicio": ancora.linha_inicio,
            "trecho_referencia": _truncar_trecho_referencia(ancora.texto, max_chars=1200),
        },
        "tema_documental": ancora.tema_documental,
        "familia_documental": ancora.familia_documental,
        "cenario_canonico_id": f"doc|{ancora.familia_documental}",
    }
    if agravo_sel is not None:
        slots["agravo"] = agravo_sel
    return slots, novo_cursor
