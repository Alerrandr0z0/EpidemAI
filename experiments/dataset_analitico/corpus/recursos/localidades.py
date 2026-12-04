"""Catálogo hierárquico de localidades IBGE (PEP 562 lazy) e detecção de vazamento."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import random
import re
from typing import Any
import unicodedata

from ..localidades_ibge import CAMINHO_SNAPSHOT_PADRAO as _CAMINHO_SNAPSHOT_IBGE
from ..localidades_ibge import calcular_sha256_conteudo_ibge
from .agravos import GRANULARIDADES_BAIRRO, PAPEIS_OFICIAIS_RECURSOS


@dataclass(frozen=True)
class LocalidadeCatalogo:
    """Localidade com UF e macrorregião para assegurar disjunção geográfica hierárquica."""

    nome: str
    uf: str
    macrorregiao: str
    granularidade: str
    municipio_pai: str | None = None
    codigo_ibge: str | None = None


UFS_DISJUNTAS_POR_PAPEL: dict[str, tuple[str, ...]] = {
    "treino": ("SP", "MG", "BA", "PR", "RS", "GO", "PA"),
    "dev_interno": ("MA", "PB", "AL", "RO"),
    "dev_calibracao": ("ES", "SC", "PI", "MS"),
    "holdout_externo": ("RJ", "DF", "AM", "RN", "AC", "AP", "RR"),
    "dev_cal_limiares": ("PE", "CE"),
    "reserva_confirmatoria": ("MT", "SE", "TO"),
}

_PAPEL_POR_UF: dict[str, str] = {
    uf: papel for papel, ufs in UFS_DISJUNTAS_POR_PAPEL.items() for uf in ufs
}

_PESOS_GRANULARIDADE_LOCAL: dict[str, float] = {
    "estado": 0.20,
    "municipio": 0.45,
    "bairro": 0.15,
    "bairro_municipio": 0.20,
}

_SUBSTRINGS_BAIRRO_GENERICO: tuple[str, ...] = (
    "sem especific", "nao informad", "não informad", "zona rural", "área rural", "area rural",
)
_PREPOSICOES_LOCATIVAS: frozenset[str] = frozenset({
    "em", "no", "na", "nos", "nas", "para", "pra", "município", "municipio", "cidade",
})
_PREPOSICOES_LOCATIVAS_CAIXA_BAIXA: frozenset[str] = frozenset({
    "em", "municipio", "cidade", "distrito",
})
_PREPOSICOES_UF_AMBIGUA: frozenset[str] = frozenset({
    "em", "no", "na", "nos", "nas", "do", "da", "de",
})
_SUBSTANTIVOS_LOCATIVOS: frozenset[str] = frozenset({
    "municipio", "cidade", "distrito",
})
_BAIRROS_GENERICOS_EXIGEM_PREFIXO: frozenset[str] = frozenset({
    "brasil", "hospital", "norte", "sul", "leste", "oeste", "republica",
})
_PREFIXOS_SAUDE_INSTITUCIONAL: frozenset[str] = frozenset({
    "vigilancia", "atencao", "educacao", "gestao", "servicos", "servico",
    "acoes", "acao", "informacao", "informacoes", "indicadores", "pesquisa",
    "residencia", "politica", "politicas", "programa", "programas",
    "sistema", "unico", "boletim", "graduacao",
})
_MUNS_K1_COMUNS_EXIGEM_SUBSTANTIVO: frozenset[str] = frozenset({
    "marco", "saude", "vitoria", "esperanca", "uniao", "reserva", "modelo",
    "socorro", "natal", "luz", "campo", "barra", "serra", "progresso",
    "triunfo", "amparo", "registro", "passos", "extrema", "recreio",
    "horizonte", "independencia", "liberdade", "corrente", "reforma",
    "remedio", "segredo", "sorriso", "trabalho", "vida", "vista",
    "fronteira", "fronteiras", "jardim", "porto", "primavera",
    "central", "contagem", "ouro", "agudo", "agudos", "datas", "placas",
    "brasileira", "propria", "campanha", "mata", "barreira", "barreiras",
    "altos", "coluna", "cristalina", "areia", "passagem", "pombos",
    "sonora", "oriente", "cortes", "delta", "capim", "estacao",
    "americana", "palmeiras",
})
_RE_TOKEN_LOCAL = re.compile(r"[A-Za-zÀ-ÿ0-9]+")
_RE_MUN_UF = re.compile(r"([A-Za-zÀ-ÿ]+(?:[\s\-'’]+[A-Za-zÀ-ÿ]+){0,7})\s*/\s*([A-Za-z]{2})\b")
_RE_BAIRRO_MUN_PAR = re.compile(
    r"\bbairro\s+([A-Za-zÀ-ÿ0-9]+(?:[\s\-'’]+[A-Za-zÀ-ÿ0-9]+){0,4})\s*"
    r"(?:,?\s*(?:em|no|na)\s+|\(\s*)([A-Za-zÀ-ÿ]+(?:[\s\-'’]+[A-Za-zÀ-ÿ]+){0,4})(?:\s*/\s*([A-Za-z]{2}))?",
    flags=re.IGNORECASE,
)
_RE_UF_SIGLA_ISOLADA = re.compile(
    r"(?:(?<![A-Za-zÀ-ÿ])(?i:em|no|na|nos|nas|de|do|da|para|pra)\s+|,\s*|/\s*)([A-Z]{2})(?![A-Za-zÀ-ÿ0-9])"
    r"|\(\s*([A-Z]{2})\s*\)",
)
_RE_SE_SEMANA_POS = re.compile(r"\s*[-/:]?\s*0*\d{1,2}\b")
_RE_MS_INST_DOC = re.compile(
    r"(?:\b(?:ministerio\s+da\s+saude|coe|guia|manual|manuais|boletim|boletins|"
    r"nota(?:\s+tecnica)?|notas(?:\s+tecnicas)?|portarias?|protocolos?|diretriz(?:es)?|"
    r"orientac(?:ao|oes)|recomendac(?:ao|oes)|normas?|normativ[oa]s?|criterios?|"
    r"definicoes|definicao|fluxogramas?|calendarios?|publicac(?:ao|oes)|documentos?|"
    r"fichas?|oficios?|informes?)\b[^.,;?!:\n]{0,45}(?:\b(?:d[oa]s?|n[oa]s?|pel[oa]s?)\s+|\(\s*)$"
    r"|\b(?:dados\s+d[oa]|segundo(?:\s+o)?|conforme(?:\s+o)?|pelo|fonte(?:\s+o)?)\s+$"
    r"|\b(?:gm|saps|saes|sctie|sectics|svsa|svs|coe|devit|deidt|dedt|cgvdi|cgpni|cgiah|cgal|cgdt|cgzv|ministerio\s+da\s+saude)\s*/\s*$)",
)


def _sem_acentos_lower(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", unicodedata.normalize("NFC", texto))
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def _normalizar_tokens_local(texto: str) -> list[str]:
    return [_sem_acentos_lower(t) for t in _RE_TOKEN_LOCAL.findall(unicodedata.normalize("NFC", texto))]


def _chave_local(texto: str) -> str:
    return " ".join(_normalizar_tokens_local(texto))


def _tokenizar_com_separadores(txt_nfc: str) -> tuple[list[str], list[str], list[str]]:
    matches = list(_RE_TOKEN_LOCAL.finditer(txt_nfc))
    toks_raw = [m.group(0) for m in matches]
    toks_norm = [_sem_acentos_lower(t) for t in toks_raw]
    seps = [txt_nfc[a.end() : b.start()] for a, b in zip(matches, matches[1:], strict=False)]
    return toks_raw, toks_norm, seps


def _tokens_contiguos(seps: list[str], idx_esq: int) -> bool:
    sep = seps[idx_esq].strip()
    return not sep or sep in {"-", "'", "’"}


def _span_contiguo(seps: list[str], i: int, k: int) -> bool:
    return all(_tokens_contiguos(seps, p) for p in range(i, i + k - 1))


def _eh_palavra_propria(palavra: str) -> bool:
    return len(palavra) >= 2 and palavra[0].isupper() and any(c.islower() for c in palavra[1:])


def _carregar_snapshot_ibge(caminho: Path = _CAMINHO_SNAPSHOT_IBGE) -> dict[str, Any]:
    if not caminho.exists():
        raise FileNotFoundError(
            f"Snapshot IBGE obrigatório ausente em {caminho}; execute dataset_analitico.corpus.localidades_ibge",
        )
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    esperado = calcular_sha256_conteudo_ibge(
        dados["ufs"], dados["municipios_por_uf"], dados["bairros_por_uf"],
    )
    if dados.get("sha256_conteudo") != esperado:
        raise ValueError(f"sha256 inválido em {caminho}")
    return dados


def _bairro_limpo_para_catalogo(nome_bairro: str) -> bool:
    limpo = nome_bairro.strip()
    if len(limpo) < 3 or any(ch in limpo for ch in "()/"):
        return False
    low = limpo.lower()
    return not (limpo.isdigit() or any(sub in low for sub in _SUBSTRINGS_BAIRRO_GENERICO))


def _colide_com_uf_outro_papel(
    chave: str,
    papel: str,
    ufs_por_papel: dict[str, set[str]],
) -> bool:
    return any(
        p_outro != papel and any(chave == u or f" {chave} " in f" {u} " for u in chaves_uf)
        for p_outro, chaves_uf in ufs_por_papel.items()
    )


def _coletar_indices_ibge(
    snapshot: dict[str, Any],
) -> tuple[
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, set[tuple[str, str]]],
]:
    ufs_por_papel: dict[str, set[str]] = {p: set() for p in PAPEIS_OFICIAIS_RECURSOS}
    for uf, info in snapshot["ufs"].items():
        ufs_por_papel[_PAPEL_POR_UF[uf]].add(_chave_local(info["nome"]))

    papeis_mun: dict[str, set[str]] = defaultdict(set)
    mun_chave_por_cod: dict[str, str] = {}
    for uf, muns in snapshot["municipios_por_uf"].items():
        papel = _PAPEL_POR_UF[uf]
        for cod, nm in muns:
            ch = _chave_local(nm)
            papeis_mun[ch].add(papel)
            mun_chave_por_cod[str(cod)] = ch

    papeis_bairro: dict[str, set[str]] = defaultdict(set)
    pares_bm_por_papel: dict[str, set[tuple[str, str]]] = {p: set() for p in PAPEIS_OFICIAIS_RECURSOS}
    for uf, bs in snapshot["bairros_por_uf"].items():
        papel = _PAPEL_POR_UF[uf]
        for cod_mun, nb in bs:
            if _bairro_limpo_para_catalogo(nb):
                ch_b = _chave_local(nb)
                papeis_bairro[ch_b].add(papel)
                ch_m = mun_chave_por_cod.get(str(cod_mun))
                if ch_m:
                    pares_bm_por_papel[papel].add((ch_b, ch_m))
    return ufs_por_papel, papeis_mun, papeis_bairro, pares_bm_por_papel


def _adicionar_bairros_papel(
    por_papel: dict[str, list[LocalidadeCatalogo]],
    snapshot: dict[str, Any],
    mun_info_por_cod: dict[str, tuple[str, str, str]],
    ufs_por_papel: dict[str, set[str]],
    papeis_mun: dict[str, set[str]],
    papeis_bairro: dict[str, set[str]],
) -> None:
    for uf in sorted(snapshot["bairros_por_uf"]):
        papel = _PAPEL_POR_UF[uf]
        for cod_mun, nome_b_raw in snapshot["bairros_por_uf"][uf]:
            nome_b = nome_b_raw.strip()
            if not _bairro_limpo_para_catalogo(nome_b) or cod_mun not in mun_info_por_cod:
                continue
            mun_canon, _, macro = mun_info_por_cod[cod_mun]
            ch_b = _chave_local(nome_b)
            elegivel_isolado = (
                len(nome_b) >= 4
                and len(papeis_bairro.get(ch_b, set())) == 1
                and ch_b not in papeis_mun
                and not _colide_com_uf_outro_papel(ch_b, papel, ufs_por_papel)
            )
            if elegivel_isolado:
                por_papel[papel].append(
                    LocalidadeCatalogo(
                        f"bairro {nome_b}", uf, macro, "bairro",
                        municipio_pai=mun_canon, codigo_ibge=cod_mun,
                    ),
                )
            por_papel[papel].append(
                LocalidadeCatalogo(
                    f"bairro {nome_b}, em {mun_canon}", uf, macro, "bairro_municipio",
                    municipio_pai=mun_canon, codigo_ibge=cod_mun,
                ),
            )


def _construir_catalogo_localidades(
    snapshot: dict[str, Any],
) -> tuple[dict[str, tuple[LocalidadeCatalogo, ...]], dict[str, Any]]:
    ufs_por_papel, papeis_mun, papeis_bairro, _ = _coletar_indices_ibge(snapshot)
    por_papel: dict[str, list[LocalidadeCatalogo]] = {p: [] for p in PAPEIS_OFICIAIS_RECURSOS}
    mun_info_por_cod: dict[str, tuple[str, str, str]] = {}

    for uf in sorted(snapshot["ufs"]):
        info = snapshot["ufs"][uf]
        papel = _PAPEL_POR_UF[uf]
        macro = info["macrorregiao"]
        por_papel[papel].append(LocalidadeCatalogo(info["nome"], uf, macro, "estado"))
        for cod_mun, nome_mun in snapshot["municipios_por_uf"].get(uf, []):
            ch_m = _chave_local(nome_mun)
            qualificar = len(papeis_mun.get(ch_m, set())) > 1 or _colide_com_uf_outro_papel(ch_m, papel, ufs_por_papel)
            mun_canon = f"{nome_mun}/{uf}" if qualificar else nome_mun
            mun_info_por_cod[cod_mun] = (mun_canon, uf, macro)
            por_papel[papel].append(
                LocalidadeCatalogo(mun_canon, uf, macro, "municipio", codigo_ibge=cod_mun),
            )

    _adicionar_bairros_papel(
        por_papel, snapshot, mun_info_por_cod, ufs_por_papel, papeis_mun, papeis_bairro,
    )
    catalogo = {p: tuple(locs) for p, locs in por_papel.items()}
    meta = {
        "origem": snapshot["origem"],
        "versao": snapshot["versao"],
        "sha256_conteudo": snapshot["sha256_conteudo"],
        "total_ufs": snapshot["total_ufs"],
        "total_municipios": snapshot["total_municipios"],
        "total_bairros": snapshot["total_bairros"],
    }
    return catalogo, meta


def _indexar_estratos_localidades(
    catalogo: dict[str, tuple[LocalidadeCatalogo, ...]],
) -> tuple[
    dict[str, dict[str, tuple[LocalidadeCatalogo, ...]]],
    dict[str, dict[str, dict[str, tuple[LocalidadeCatalogo, ...]]]],
]:
    estratos: dict[str, dict[str, tuple[LocalidadeCatalogo, ...]]] = {}
    bairros_por_mun: dict[str, dict[str, dict[str, tuple[LocalidadeCatalogo, ...]]]] = {}
    for p_est, locs_est in catalogo.items():
        por_gran: dict[str, list[LocalidadeCatalogo]] = defaultdict(list)
        b_mun: dict[str, dict[str, list[LocalidadeCatalogo]]] = defaultdict(lambda: defaultdict(list))
        for loc in locs_est:
            por_gran[loc.granularidade].append(loc)
            if loc.granularidade in GRANULARIDADES_BAIRRO and loc.municipio_pai:
                b_mun[loc.granularidade][loc.municipio_pai].append(loc)
        estratos[p_est] = {g: tuple(v) for g, v in por_gran.items()}
        bairros_por_mun[p_est] = {g: {m: tuple(bs) for m, bs in mp.items()} for g, mp in b_mun.items()}
    return estratos, bairros_por_mun


@lru_cache(maxsize=1)
def _estado_ibge_lazy() -> dict[str, Any]:
    """Carrega o snapshot IBGE e índices apenas na primeira chamada real (zero I/O no import)."""
    snapshot = _carregar_snapshot_ibge()
    catalogo, meta = _construir_catalogo_localidades(snapshot)
    locais_por_papel = {
        papel: tuple(dict.fromkeys(loc.nome for loc in locs))
        for papel, locs in catalogo.items()
    }
    por_nome_e_papel = {papel: {loc.nome: loc for loc in locs} for papel, locs in catalogo.items()}
    estratos, bairros_por_mun = _indexar_estratos_localidades(catalogo)
    return {
        "snapshot": snapshot,
        "catalogo": catalogo,
        "meta": meta,
        "locais_por_papel": locais_por_papel,
        "por_nome_e_papel": por_nome_e_papel,
        "estratos": estratos,
        "bairros_por_mun": bairros_por_mun,
    }


def obter_catalogo_localidades() -> dict[str, tuple[LocalidadeCatalogo, ...]]:
    """Retorna o catálogo de localidades IBGE por papel (carregamento preguiçoso)."""
    return _estado_ibge_lazy()["catalogo"]


def obter_meta_catalogo_localidades() -> dict[str, Any]:
    """Retorna metadados e SHA-256 do snapshot IBGE (carregamento preguiçoso)."""
    return _estado_ibge_lazy()["meta"]


def obter_locais_disjuntos_por_papel() -> dict[str, tuple[str, ...]]:
    """Retorna tuplas deduplicadas de nomes de localidade por papel."""
    return _estado_ibge_lazy()["locais_por_papel"]


def __getattr__(nome: str) -> Any:
    if nome == "LOCALIDADES_CATALOGO":
        return obter_catalogo_localidades()
    if nome == "CATALOGO_LOCALIDADES_META":
        return obter_meta_catalogo_localidades()
    if nome == "LOCAIS_DISJUNTOS_POR_PAPEL":
        return obter_locais_disjuntos_por_papel()
    raise AttributeError(f"módulo {__name__!r} não possui atributo {nome!r}")


def sortear_local_estratificado(
    papel: str,
    rng: random.Random,
    *,
    permitir_bairro: bool = True,
) -> LocalidadeCatalogo:
    """Sorteia localidade com estratificação por granularidade e uniformidade sobre municípios."""
    estado = _estado_ibge_lazy()
    por_gran = estado["estratos"][papel]
    pesos = {
        g: w
        for g, w in _PESOS_GRANULARIDADE_LOCAL.items()
        if por_gran.get(g) and (permitir_bairro or g not in GRANULARIDADES_BAIRRO)
    }
    granularidades = list(pesos)
    gran_escolhida = rng.choices(granularidades, weights=[pesos[g] for g in granularidades], k=1)[0]
    if gran_escolhida in GRANULARIDADES_BAIRRO:
        por_mun = estado["bairros_por_mun"][papel][gran_escolhida]
        muns = tuple(por_mun)
        if muns:
            mun_escolhido = rng.choice(muns)
            return rng.choice(por_mun[mun_escolhido])
    return rng.choice(por_gran[gran_escolhida])


@lru_cache(maxsize=1)
def _tabelas_globais_ibge() -> tuple[
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, set[tuple[str, str]]],
    dict[str, frozenset[str]],
    frozenset[str],
]:
    snapshot = _estado_ibge_lazy()["snapshot"]
    ufs_por_papel, papeis_mun, papeis_bairro, pares_bm = _coletar_indices_ibge(snapshot)
    muns_por_uf = {
        uf.lower(): frozenset(_chave_local(nm) for _, nm in muns)
        for uf, muns in snapshot["municipios_por_uf"].items()
    }
    muns_todos = frozenset(papeis_mun)
    return ufs_por_papel, papeis_mun, papeis_bairro, pares_bm, muns_por_uf, muns_todos


def _chaves_exclusivas(mapa: dict[str, set[str]], excluir_papel: str, bloqueados: frozenset[str] = frozenset()) -> frozenset[str]:
    return frozenset(ch for ch, ps in mapa.items() if ps and excluir_papel not in ps and ch not in bloqueados)


def _chaves_do_papel(mapa: dict[str, set[str]], papel: str, bloqueados: frozenset[str] = frozenset()) -> frozenset[str]:
    return frozenset(ch for ch, ps in mapa.items() if papel in ps and ch not in bloqueados)


@lru_cache(maxsize=8)
def _indice_vazamento_papel(papel: str) -> dict[str, Any]:
    """Constrói conjuntos estruturais de detecção de vazamento exclusivamente a partir do snapshot IBGE."""
    ufs_por_papel, papeis_mun, papeis_bairro, pares_bm, muns_por_uf, muns_todos = _tabelas_globais_ibge()
    ufs_prop = frozenset(ufs_por_papel[papel])
    ufs_outros = frozenset(u for p, us in ufs_por_papel.items() if p != papel for u in us)
    siglas_outros = frozenset(u.lower() for p, us in UFS_DISJUNTAS_POR_PAPEL.items() if p != papel for u in us)
    muns_outros = _chaves_exclusivas(papeis_mun, papel)
    bairros_prop = _chaves_do_papel(papeis_bairro, papel)
    pares_prop = frozenset(pares_bm[papel])
    pares_outros = frozenset(par for p, prs in pares_bm.items() if p != papel for par in prs) - pares_prop
    return {
        "ufs_prop": ufs_prop,
        "ufs_outros": ufs_outros,
        "siglas_prop": frozenset(u.lower() for u in UFS_DISJUNTAS_POR_PAPEL[papel]),
        "siglas_outros": siglas_outros,
        "muns_outros": muns_outros,
        "muns_prop_seguros": _chaves_do_papel(papeis_mun, papel, ufs_outros),
        "bairros_prop": bairros_prop,
        "bairros_prop_seguros": _chaves_do_papel(papeis_bairro, papel, ufs_outros | muns_outros),
        "bairros_outros": _chaves_exclusivas(papeis_bairro, papel, frozenset(papeis_mun)),
        "pares_bm_prop": pares_prop,
        "pares_bm_outros": pares_outros,
        "muns_por_uf": muns_por_uf,
        "muns_todos": muns_todos,
    }


def eh_ms_institucional(texto: str, pos_uf: int) -> bool:
    """Retorna True quando ``MS`` em ``pos_uf`` refere-se ao Ministério da Saúde."""
    janela = texto[max(0, pos_uf - 70) : pos_uf]
    oracao = re.split(r"[.,;?!:\n]", janela)[-1]
    return bool(_RE_MS_INST_DOC.search(_sem_acentos_lower(oracao)))


def _detectar_mun_uf_proibido(
    txt_nfc: str,
    siglas_outros: frozenset[str],
    muns_por_uf: dict[str, frozenset[str]],
) -> str | None:
    for left, uf_sigla in _RE_MUN_UF.findall(txt_nfc):
        uf_low = uf_sigla.lower()
        if uf_low not in siglas_outros:
            continue
        muns_uf = muns_por_uf.get(uf_low, frozenset())
        toks_left = _normalizar_tokens_local(left)
        for j in range(len(toks_left)):
            sufixo = " ".join(toks_left[j:])
            if len(sufixo) >= 3 and sufixo in muns_uf:
                return f"{sufixo}/{uf_sigla}"
    return None


def _detectar_par_bairro_mun_proibido(
    txt_nfc: str,
    siglas_outros: frozenset[str],
    pares_bm_outros: frozenset[tuple[str, str]],
    *,
    pares_bm_prop: frozenset[tuple[str, str]] = frozenset(),
    frases_permitidas: frozenset[str] = frozenset(),
) -> str | None:
    for bairro_raw, mun_raw, uf_opt in _RE_BAIRRO_MUN_PAR.findall(txt_nfc):
        if uf_opt and uf_opt.lower() not in siglas_outros:
            continue
        ch_b = _chave_local(bairro_raw)
        toks_m = _normalizar_tokens_local(mun_raw)
        for j in range(len(toks_m), 0, -1):
            ch_m = " ".join(toks_m[:j])
            if (
                (ch_b, ch_m) in pares_bm_prop
                or f"bairro {ch_b} em {ch_m}" in frases_permitidas
                or f"bairro {ch_b} {ch_m}" in frases_permitidas
            ):
                break
            if (ch_b, ch_m) in pares_bm_outros:
                return f"bairro {ch_b}, em {ch_m}"
    return None


def _detectar_uf_sigla_proibida(
    txt_nfc: str,
    siglas_outros: frozenset[str],
) -> str | None:
    for m in _RE_UF_SIGLA_ISOLADA.finditer(txt_nfc):
        grupo = 1 if m.group(1) is not None else 2
        uf = m.group(grupo)
        if uf.lower() not in siglas_outros:
            continue
        if uf == "SE" and _RE_SE_SEMANA_POS.match(txt_nfc[m.end(grupo) :]):
            continue
        if uf == "MS" and eh_ms_institucional(txt_nfc, m.start(grupo)):
            continue
        return uf
    return None


def _normalizar_locais_permitidos(
    locais_permitidos: Iterable[str] | None,
    ufs_outros: frozenset[str],
) -> frozenset[str]:
    if not locais_permitidos:
        return frozenset()
    frases: set[str] = set()
    for loc in locais_permitidos:
        if not isinstance(loc, str) or not loc.strip():
            continue
        ch = _chave_local(loc)
        if ch and ch not in ufs_outros:
            frases.add(ch)
        if ", em " in loc:
            b_parte, m_parte = loc.split(", em ", 1)
            ch_b = _chave_local(b_parte)
            ch_m = _chave_local(m_parte)
            ch_b_sem = ch_b[7:].strip() if ch_b.startswith("bairro ") else ch_b
            for cand in (ch_b, f"{ch_b} {ch_m}", f"{ch_b_sem} em {ch_m}", f"{ch_b_sem} {ch_m}"):
                if cand.strip() and cand not in ufs_outros:
                    frases.add(cand)
        elif ch.startswith("bairro "):
            sem = ch[7:].strip()
            if len(sem) >= 3 and sem not in ufs_outros:
                frases.add(sem)
    return frozenset(frases)


def _prox_eh_continuacao_nome_proprio(
    i: int,
    k: int,
    toks_raw: list[str],
    tokens: list[str],
    seps: list[str],
) -> bool:
    pos = i + k
    if pos >= len(toks_raw) or not _tokens_contiguos(seps, pos - 1):
        return False
    if _eh_palavra_propria(toks_raw[pos]):
        return True
    return (
        tokens[pos] in {"de", "da", "do", "dos", "das", "d"}
        and pos + 1 < len(toks_raw)
        and _tokens_contiguos(seps, pos)
        and _eh_palavra_propria(toks_raw[pos + 1])
    )


def _span_eh_par_bm_valido(
    i: int,
    k: int,
    tokens: list[str],
    pares_bm_prop: frozenset[tuple[str, str]],
) -> bool:
    if k < 3 or tokens[i] != "bairro":
        return False
    for split_idx in range(i + 2, i + k):
        b_ch = " ".join(tokens[i + 1 : split_idx])
        m_start = split_idx + 1 if tokens[split_idx] in {"em", "de"} else split_idx
        if m_start < i + k and (b_ch, " ".join(tokens[m_start : i + k])) in pares_bm_prop:
            return True
    return False


def _span_eh_mun_uf_valido(
    i: int,
    k: int,
    tokens: list[str],
    toks_raw: list[str],
    seps: list[str],
    ind: dict[str, Any],
) -> bool:
    if k < 2:
        return False
    uf_low = tokens[i + k - 1]
    if uf_low not in ind["siglas_prop"] or not toks_raw[i + k - 1].isupper():
        return False
    if not _span_contiguo(seps, i, k - 1) or seps[i + k - 2].strip() not in {"/", ",", "-", "–", "("}:
        return False
    if " ".join(tokens[i : i + k - 1]) not in ind["muns_por_uf"].get(uf_low, frozenset()):
        return False
    if (
        uf_low == "se"
        and i + k < len(toks_raw)
        and seps[i + k - 1].strip() in {"", "-", "/", ":"}
        and re.fullmatch(r"0*\d{1,2}", toks_raw[i + k])
    ):
        return False
    return True


def _span_eh_local_valido(
    i: int,
    k: int,
    tokens: list[str],
    toks_raw: list[str],
    seps: list[str],
    ind: dict[str, Any],
    frases_permitidas: frozenset[str],
) -> bool:
    sub = " ".join(tokens[i : i + k])
    if sub in frases_permitidas:
        return True
    if sub == "rio de janeiro caracas" and _span_contiguo(seps, i, 3) and seps[i + 2].strip() in {"/", "-", "–", ""}:
        return True
    if sub in ind["ufs_prop"] and _span_contiguo(seps, i, k):
        return True
    if _span_eh_mun_uf_valido(i, k, tokens, toks_raw, seps, ind):
        return True
    if _prox_eh_continuacao_nome_proprio(i, k, toks_raw, tokens, seps):
        return False
    if _span_eh_par_bm_valido(i, k, tokens, ind["pares_bm_prop"]):
        return True
    if not _span_contiguo(seps, i, k):
        return False
    if k >= 2 and (sub in ind["muns_prop_seguros"] or sub in ind["bairros_prop_seguros"]):
        return True
    return k >= 3 and tokens[i] == "bairro" and " ".join(tokens[i + 1 : i + k]) in ind["bairros_prop_seguros"]


def _marcar_mascara_permitida(
    tokens: list[str],
    toks_raw: list[str],
    seps: list[str],
    ind: dict[str, Any],
    frases_permitidas: frozenset[str],
) -> list[bool]:
    n = len(tokens)
    masc = [False] * n
    for k in range(min(10, n), 0, -1):
        for i in range(n - k + 1):
            if _span_eh_local_valido(i, k, tokens, toks_raw, seps, ind, frases_permitidas):
                for pos in range(i, i + k):
                    masc[pos] = True
    return masc


def _eh_contexto_locativo_geral(
    i: int,
    toks_norm: list[str],
    seps: list[str],
    preps: frozenset[str],
) -> bool:
    if i > 0 and _tokens_contiguos(seps, i - 1) and toks_norm[i - 1] in preps:
        return True
    return (
        i > 1
        and _tokens_contiguos(seps, i - 1)
        and _tokens_contiguos(seps, i - 2)
        and toks_norm[i - 1] == "de"
        and toks_norm[i - 2] in _SUBSTANTIVOS_LOCATIVOS
    )


def _eh_borda_nome_proprio(i: int, k: int, toks_raw: list[str], seps: list[str]) -> bool:
    if not (_eh_palavra_propria(toks_raw[i]) and _eh_palavra_propria(toks_raw[i + k - 1])):
        return False
    prev_title = i > 0 and _tokens_contiguos(seps, i - 1) and _eh_palavra_propria(toks_raw[i - 1])
    next_title = (i + k < len(toks_raw)) and _tokens_contiguos(seps, i + k - 1) and _eh_palavra_propria(toks_raw[i + k])
    return not (prev_title or next_title)


def _cand_uf_vazamento(
    i: int,
    k: int,
    cand: str,
    toks_raw: list[str],
    toks_norm: list[str],
    seps: list[str],
    ufs_outros: frozenset[str],
) -> str | None:
    if cand not in ufs_outros:
        return None
    if cand in _PREPOSICOES_LOCATIVAS:
        tem_acento = any(ch != unicodedata.normalize("NFKD", ch) for ch in toks_raw[i : i + k])
        title_loc = _eh_palavra_propria(toks_raw[i]) and _eh_contexto_locativo_geral(
            i, toks_norm, seps, _PREPOSICOES_UF_AMBIGUA,
        )
        return cand if (tem_acento or title_loc) else None
    if k == 1 and i > 0 and toks_raw[i - 1].isdigit():
        return None
    return cand


def _match_toponimo_regras(
    *,
    cand: str,
    eh_mun: bool,
    len_texto: int,
    k: int,
    borda_titulo: bool,
    prox_title: bool,
    ctx_geral: bool,
    ctx_baixo: bool,
) -> str | None:
    if eh_mun and len_texto == k:
        return cand
    if borda_titulo and (k >= 2 or ctx_geral):
        return cand
    if prox_title:
        return None
    if k >= 2 and (ctx_geral if eh_mun else ctx_baixo):
        return cand
    if eh_mun and k == 1 and ctx_baixo:
        return cand
    return None


def _checar_bairro_prefixo(
    i: int,
    k: int,
    toks_norm: list[str],
    seps: list[str],
    ind: dict[str, Any],
    prox_title: bool,
) -> str | None:
    if k < 2 or toks_norm[i] != "bairro" or prox_title:
        return None
    if seps[i].strip() not in {"", ":"} or not _span_contiguo(seps, i + 1, k - 1):
        return None
    sub = " ".join(toks_norm[i + 1 : i + k])
    return f"bairro {sub}" if (sub in ind["bairros_outros"] or sub in ind["muns_outros"]) else None


def _eh_locucao_institucional_saude(i: int, toks_norm: list[str], seps: list[str]) -> bool:
    return (
        i >= 2
        and toks_norm[i - 1] == "em"
        and _tokens_contiguos(seps, i - 1)
        and _tokens_contiguos(seps, i - 2)
        and toks_norm[i - 2] in _PREFIXOS_SAUDE_INSTITUCIONAL
    )


def _checar_cand_ngram(
    i: int,
    k: int,
    toks_raw: list[str],
    toks_norm: list[str],
    seps: list[str],
    ind: dict[str, Any],
    *,
    exigir_substantivo_em_k1_baixo: bool = False,
) -> str | None:
    prox_title = (i + k < len(toks_raw)) and _tokens_contiguos(seps, i + k - 1) and _eh_palavra_propria(toks_raw[i + k])
    bairro_hit = _checar_bairro_prefixo(i, k, toks_norm, seps, ind, prox_title)
    if bairro_hit is not None:
        return bairro_hit
    if k >= 2 and not _span_contiguo(seps, i, k):
        return None
    cand = " ".join(toks_norm[i : i + k])
    uf_hit = _cand_uf_vazamento(i, k, cand, toks_raw, toks_norm, seps, ind["ufs_outros"])
    if uf_hit is not None:
        return uf_hit
    eh_mun = cand in ind["muns_outros"]
    if not eh_mun and cand not in ind["bairros_outros"]:
        return None
    if cand == "saude" and _eh_locucao_institucional_saude(i, toks_norm, seps):
        return None
    if cand == "marco" and "ç" in toks_raw[i].lower():
        return None
    if not eh_mun and k == 1 and cand in _BAIRROS_GENERICOS_EXIGEM_PREFIXO:
        return None
    exigir_subst = k == 1 and (exigir_substantivo_em_k1_baixo or cand in _MUNS_K1_COMUNS_EXIGEM_SUBSTANTIVO)
    preps_baixo = _SUBSTANTIVOS_LOCATIVOS if exigir_subst else _PREPOSICOES_LOCATIVAS_CAIXA_BAIXA
    return _match_toponimo_regras(
        cand=cand,
        eh_mun=eh_mun,
        len_texto=len(toks_norm),
        k=k,
        borda_titulo=_eh_borda_nome_proprio(i, k, toks_raw, seps),
        prox_title=prox_title,
        ctx_geral=_eh_contexto_locativo_geral(i, toks_norm, seps, _PREPOSICOES_LOCATIVAS),
        ctx_baixo=_eh_contexto_locativo_geral(i, toks_norm, seps, preps_baixo),
    )


def detectar_vazamento_local_texto(
    texto: str,
    papel: str,
    *,
    locais_permitidos: Iterable[str] | None = None,
) -> str | None:
    """Retorna o topônimo vazado de outro papel (accent/case-insensitive) sobre o catálogo IBGE."""
    if not texto or papel not in PAPEIS_OFICIAIS_RECURSOS:
        return None
    ind = _indice_vazamento_papel(papel)
    txt_nfc = unicodedata.normalize("NFC", texto)
    hit_qual = _detectar_mun_uf_proibido(txt_nfc, ind["siglas_outros"], ind["muns_por_uf"])
    if hit_qual is not None:
        return hit_qual
    frases = _normalizar_locais_permitidos(locais_permitidos, ind["ufs_outros"])
    hit_bm = _detectar_par_bairro_mun_proibido(
        txt_nfc,
        ind["siglas_outros"],
        ind["pares_bm_outros"],
        pares_bm_prop=ind["pares_bm_prop"],
        frases_permitidas=frases,
    )
    if hit_bm is not None:
        return hit_bm
    hit_uf = _detectar_uf_sigla_proibida(txt_nfc, ind["siglas_outros"])
    if hit_uf is not None:
        return hit_uf

    toks_raw, toks_norm, seps = _tokenizar_com_separadores(txt_nfc)
    masc = _marcar_mascara_permitida(toks_norm, toks_raw, seps, ind, frases)
    n = len(toks_norm)
    for i in range(n):
        for k in range(min(6, n - i), 0, -1):
            if any(masc[i : i + k]):
                continue
            hit = _checar_cand_ngram(i, k, toks_raw, toks_norm, seps, ind)
            if hit is not None:
                return hit
    return None


@lru_cache(maxsize=1)
def _indice_todos_locais() -> dict[str, Any]:
    ufs_por_papel, papeis_mun, papeis_bairro, pares_bm, muns_por_uf, muns_todos = _tabelas_globais_ibge()
    return {
        "ufs_outros": frozenset(u for us in ufs_por_papel.values() for u in us),
        "siglas_outros": frozenset(u.lower() for us in UFS_DISJUNTAS_POR_PAPEL.values() for u in us),
        "muns_outros": muns_todos,
        "bairros_outros": frozenset(ch for ch, ps in papeis_bairro.items() if ps and ch not in muns_todos),
        "pares_bm_outros": frozenset(par for prs in pares_bm.values() for par in prs),
        "muns_por_uf": muns_por_uf,
    }


def detectar_qualquer_local_texto(texto: str) -> str | None:
    """Detecta qualquer UF, município ou bairro brasileiro do catálogo IBGE em ``texto``."""
    if not texto or not texto.strip():
        return None
    ind = _indice_todos_locais()
    txt_nfc = unicodedata.normalize("NFC", texto)
    hit_qual = _detectar_mun_uf_proibido(txt_nfc, ind["siglas_outros"], ind["muns_por_uf"])
    if hit_qual is not None:
        return hit_qual
    hit_bm = _detectar_par_bairro_mun_proibido(txt_nfc, ind["siglas_outros"], ind["pares_bm_outros"])
    if hit_bm is not None:
        return hit_bm
    hit_uf = _detectar_uf_sigla_proibida(txt_nfc, ind["siglas_outros"])
    if hit_uf is not None:
        return hit_uf

    toks_raw, toks_norm, seps = _tokenizar_com_separadores(txt_nfc)
    n = len(toks_norm)
    for i in range(n):
        for k in range(min(6, n - i), 0, -1):
            hit = _checar_cand_ngram(
                i, k, toks_raw, toks_norm, seps, ind, exigir_substantivo_em_k1_baixo=True,
            )
            if hit is not None:
                return hit
    return None
