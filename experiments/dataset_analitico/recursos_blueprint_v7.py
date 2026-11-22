"""Catálogo semântico tipado, âncoras documentais por família e contratos de Blueprint v7 (ADR-007)."""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .acervo_documental_v7 import auditar_filtragem_acervo_2024, carregar_paragrafos_acervo_2024, classificar_elegibilidade_bloco
from .coletar_localidades_ibge_v7 import CAMINHO_SNAPSHOT_PADRAO as _CAMINHO_SNAPSHOT_IBGE
from .coletar_localidades_ibge_v7 import calcular_sha256_conteudo_ibge

PAPEIS_OFICIAIS_RECURSOS: tuple[str, ...] = (
    "treino",
    "dev_interno",
    "dev_calibracao",
    "holdout_externo",
    "dev_cal_limiares",
    "reserva_confirmatoria",
)

DECISOES_VALIDAS_K5: tuple[str, ...] = (
    "executar",
    "clarificar",
    "fora_escopo",
    "nao_respondível",
    "documental",
)

ESTILOS_SUPERFICIE: tuple[str, ...] = (
    "telegrafico_chat",
    "coloquial_tecnico",
    "formal_institucional",
    "indireto_eliptico_historico",
)

DENSIDADES_SLOTS: tuple[str, ...] = ("minima", "media", "completa", "eliptica_historico")

CONECTIVOS_NEUTROS: tuple[str, ...] = (
    " e ",
    ", além disso ",
    "; também ",
    ", e aproveitando, ",
    " — e quanto a ",
    ". Também gostaria de saber sobre ",
)

CONECTIVOS_EXPLICITOS: tuple[str, ...] = (
    " e depois, com base nisso, ",
    " e, considerando esse resultado, ",
    ", e na sequência ",
)

CANAL_POR_ESTILO: dict[str, tuple[str, ...]] = {
    "telegrafico_chat": ("whatsapp_plantao", "barra_busca_bi"),
    "coloquial_tecnico": ("chat_tecnico_vigilancia", "mensagem_equipe_upa"),
    "formal_institucional": ("email_cievs", "relatorio_boletim_ses"),
    "indireto_eliptico_historico": ("dialogo_multiturno", "acompanhamento_analitico"),
}

PESOS_PARTICIONAMENTO_PADRAO: dict[str, int] = {
    "treino": 55,
    "dev_interno": 10,
    "dev_calibracao": 10,
    "holdout_externo": 10,
    "dev_cal_limiares": 5,
    "reserva_confirmatoria": 10,
}

_METRICAS_BASE_NOTIFICACAO: tuple[str, ...] = (
    "total absoluto de notificações",
    "número de óbitos confirmados",
    "taxa de mortalidade por 100 mil habitantes",
    "incidência acumulada",
    "mediana de dias entre sintomas e coleta",
    "distribuição por faixa etária",
    "série semanal comparada ao ano anterior",
    "percentual de encerramento oportuno em 60 dias",
)

_METRICAS_INTERNACAO: tuple[str, ...] = (
    "taxa de letalidade hospitalar",
    "proporção de internações em UTI",
)


@dataclass(frozen=True)
class PerfilAgravo:
    """Perfil semântico de agravo com métricas, subgrupos e aliases documentais compatíveis."""

    nome: str
    grupo_sindromico: str
    aliases_busca: tuple[str, ...]
    metricas_compativeis: tuple[str, ...]
    subgrupos_compativeis: tuple[str, ...]


_SUBGRUPOS_GERAIS: tuple[str, ...] = (
    "idosos acima de 60 anos",
    "crianças menores de 5 anos",
    "gestantes e puérperas",
    "pacientes com comorbidades cardiovasculares",
    "pessoas vivendo com imunossupressão",
    "casos hospitalizados em leito de UTI",
    "população indígena",
    "profissionais de saúde",
)

_SUBGRUPOS_CRONICO_AMBULATORIAL: tuple[str, ...] = (
    "idosos acima de 60 anos",
    "gestantes e puérperas",
    "pessoas vivendo com imunossupressão",
    "população indígena",
    "profissionais de saúde",
)


PERFIS_AGRAVOS: tuple[PerfilAgravo, ...] = (
    PerfilAgravo(
        nome="SRAG",
        grupo_sindromico="respiratorio",
        aliases_busca=("srag", "síndrome respiratória aguda grave"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR", "excesso de internações respiratórias"),
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="influenza A",
        grupo_sindromico="respiratorio",
        aliases_busca=("influenza", "gripe"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR", "excesso de internações respiratórias"),
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="COVID-19",
        grupo_sindromico="respiratorio",
        aliases_busca=("covid-19", "sars-cov-2", "coronavírus"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR", "excesso de internações respiratórias"),
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="vírus sincicial respiratório (VSR)",
        grupo_sindromico="respiratorio",
        aliases_busca=("vírus sincicial respiratório", "vsr"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR", "excesso de internações respiratórias"),
        subgrupos_compativeis=("crianças menores de 5 anos", "idosos acima de 60 anos", "pacientes com comorbidades cardiovasculares", "casos hospitalizados em leito de UTI", "população indígena"),
    ),
    PerfilAgravo(
        nome="dengue",
        grupo_sindromico="arbovirose",
        aliases_busca=("dengue",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="chikungunya",
        grupo_sindromico="arbovirose",
        aliases_busca=("chikungunya",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="Zika",
        grupo_sindromico="arbovirose",
        aliases_busca=("zika",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="febre amarela",
        grupo_sindromico="arbovirose",
        aliases_busca=("febre amarela",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="sarampo",
        grupo_sindromico="imunoprevenivel",
        aliases_busca=("sarampo",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="rubéola",
        grupo_sindromico="imunoprevenivel",
        aliases_busca=("rubéola", "rubeola"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=("crianças menores de 5 anos", "gestantes e puérperas", "população indígena", "profissionais de saúde"),
    ),
    PerfilAgravo(
        nome="meningite meningocócica",
        grupo_sindromico="imunoprevenivel",
        aliases_busca=("meningite", "meningocócica", "meningococo"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="tuberculose pulmonar",
        grupo_sindromico="cronico_infeccioso",
        aliases_busca=("tuberculose",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO,
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="hanseníase",
        grupo_sindromico="cronico_infeccioso",
        aliases_busca=("hanseníase", "hanseniase"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO,
        subgrupos_compativeis=_SUBGRUPOS_CRONICO_AMBULATORIAL,
    ),
    PerfilAgravo(
        nome="leptospirose",
        grupo_sindromico="zoonose",
        aliases_busca=("leptospirose",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO,
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="malária",
        grupo_sindromico="zoonose",
        aliases_busca=("malária", "malaria"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO,
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="coqueluche",
        grupo_sindromico="imunoprevenivel",
        aliases_busca=("coqueluche", "pertussis"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="hepatite A",
        grupo_sindromico="hepatico",
        aliases_busca=("hepatite a", "hepatites virais"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO,
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
    PerfilAgravo(
        nome="hepatite B",
        grupo_sindromico="hepatico",
        aliases_busca=("hepatite b", "hepatites virais"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO,
        subgrupos_compativeis=_SUBGRUPOS_GERAIS,
    ),
)

AGRAVOS_POR_NOME: dict[str, PerfilAgravo] = {p.nome: p for p in PERFIS_AGRAVOS}
AGRAVOS_CATALOGO: tuple[str, ...] = tuple(p.nome for p in PERFIS_AGRAVOS)
METRICAS_EXECUCAO: tuple[str, ...] = _METRICAS_BASE_NOTIFICACAO + _METRICAS_INTERNACAO + (
    "taxa de positividade em RT-PCR",
    "excesso de internações respiratórias",
)
SUBGRUPOS_EPIDEMIO: tuple[str, ...] = _SUBGRUPOS_GERAIS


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
    "treino": ("SP", "MG", "BA", "PR", "RS", "GO"),
    "dev_interno": ("MA", "PB", "AL", "RO"),
    "dev_calibracao": ("ES", "SC", "PI", "MS"),
    "holdout_externo": ("RJ", "DF", "AM", "RN", "AC", "AP", "RR"),
    "dev_cal_limiares": ("PE", "CE"),
    "reserva_confirmatoria": ("MT", "SE", "PA", "TO"),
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
_SUBSTANTIVOS_LOCATIVOS: frozenset[str] = frozenset({
    "município", "municipio", "cidade", "distrito",
})
_RE_TOKEN_LOCAL = re.compile(r"[A-Za-zÀ-Úà-ú0-9]+")
_RE_MUN_UF = re.compile(r"([A-Za-zÀ-Úà-ú]+(?:\s+[A-Za-zÀ-Úà-ú]+){0,6})\s*/\s*([A-Z]{2})\b")


def _normalizar_tokens_local(texto: str) -> list[str]:
    return [t.lower() for t in _RE_TOKEN_LOCAL.findall(unicodedata.normalize("NFC", texto))]


def _chave_local(texto: str) -> str:
    return " ".join(_normalizar_tokens_local(texto))


def _eh_palavra_propria(palavra: str) -> bool:
    return len(palavra) >= 2 and palavra[0].isupper() and any(c.islower() for c in palavra[1:])


def _carregar_snapshot_ibge(caminho: Path = _CAMINHO_SNAPSHOT_IBGE) -> dict[str, Any]:
    if not caminho.exists():
        raise FileNotFoundError(
            f"Snapshot IBGE obrigatório ausente em {caminho}; execute coletar_localidades_ibge_v7.py",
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
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    ufs_por_papel: dict[str, set[str]] = {p: set() for p in PAPEIS_OFICIAIS_RECURSOS}
    for uf, info in snapshot["ufs"].items():
        ufs_por_papel[_PAPEL_POR_UF[uf]].add(_chave_local(info["nome"]))

    papeis_mun: dict[str, set[str]] = defaultdict(set)
    for uf, muns in snapshot["municipios_por_uf"].items():
        for _, nm in muns:
            papeis_mun[_chave_local(nm)].add(_PAPEL_POR_UF[uf])

    papeis_bairro: dict[str, set[str]] = defaultdict(set)
    for uf, bs in snapshot["bairros_por_uf"].items():
        for _, nb in bs:
            if _bairro_limpo_para_catalogo(nb):
                papeis_bairro[_chave_local(nb)].add(_PAPEL_POR_UF[uf])
    return ufs_por_papel, papeis_mun, papeis_bairro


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
    ufs_por_papel, papeis_mun, papeis_bairro = _coletar_indices_ibge(snapshot)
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


_SNAPSHOT_IBGE_CARREGADO = _carregar_snapshot_ibge()
LOCALIDADES_CATALOGO, CATALOGO_LOCALIDADES_META = _construir_catalogo_localidades(_SNAPSHOT_IBGE_CARREGADO)

LOCAIS_DISJUNTOS_POR_PAPEL: dict[str, tuple[str, ...]] = {
    papel: tuple(dict.fromkeys(loc.nome for loc in locs))
    for papel, locs in LOCALIDADES_CATALOGO.items()
}

_LOCAL_POR_NOME_E_PAPEL: dict[str, dict[str, LocalidadeCatalogo]] = {
    papel: {loc.nome: loc for loc in locs}
    for papel, locs in LOCALIDADES_CATALOGO.items()
}

_LOCAIS_ESTRATO: dict[str, dict[str, tuple[LocalidadeCatalogo, ...]]] = {}
_BAIRROS_POR_MUNICIPIO: dict[str, dict[str, dict[str, tuple[LocalidadeCatalogo, ...]]]] = {}
for _p_est, _locs_est in LOCALIDADES_CATALOGO.items():
    _por_gran: dict[str, list[LocalidadeCatalogo]] = defaultdict(list)
    _b_mun: dict[str, dict[str, list[LocalidadeCatalogo]]] = defaultdict(lambda: defaultdict(list))
    for _loc in _locs_est:
        _por_gran[_loc.granularidade].append(_loc)
        if _loc.granularidade in {"bairro", "bairro_municipio"} and _loc.municipio_pai:
            _b_mun[_loc.granularidade][_loc.municipio_pai].append(_loc)
    _LOCAIS_ESTRATO[_p_est] = {g: tuple(v) for g, v in _por_gran.items()}
    _BAIRROS_POR_MUNICIPIO[_p_est] = {
        g: {m: tuple(bs) for m, bs in mp.items()}
        for g, mp in _b_mun.items()
    }


def sortear_local_estratificado(papel: str, rng: random.Random) -> LocalidadeCatalogo:
    """Sorteia localidade com estratificação por granularidade e uniformidade sobre municípios."""
    por_gran = _LOCAIS_ESTRATO[papel]
    pesos = {g: w for g, w in _PESOS_GRANULARIDADE_LOCAL.items() if por_gran.get(g)}
    granularidades = list(pesos)
    gran_escolhida = rng.choices(granularidades, weights=[pesos[g] for g in granularidades], k=1)[0]
    if gran_escolhida in {"bairro", "bairro_municipio"}:
        por_mun = _BAIRROS_POR_MUNICIPIO[papel][gran_escolhida]
        muns = tuple(por_mun)
        if muns:
            mun_escolhido = rng.choice(muns)
            return rng.choice(por_mun[mun_escolhido])
    return rng.choice(por_gran[gran_escolhida])


@lru_cache(maxsize=1)
def _tabelas_globais_ibge() -> tuple[
    dict[str, set[str]], dict[str, set[str]], dict[str, set[str]], dict[str, frozenset[str]], frozenset[str],
]:
    ufs_por_papel, papeis_mun, papeis_bairro = _coletar_indices_ibge(_SNAPSHOT_IBGE_CARREGADO)
    muns_por_uf = {
        uf.lower(): frozenset(_chave_local(nm) for _, nm in muns)
        for uf, muns in _SNAPSHOT_IBGE_CARREGADO["municipios_por_uf"].items()
    }
    muns_todos = frozenset(papeis_mun)
    return ufs_por_papel, papeis_mun, papeis_bairro, muns_por_uf, muns_todos


@lru_cache(maxsize=8)
def _indice_vazamento_papel(
    papel: str,
) -> tuple[
    frozenset[str],
    frozenset[str],
    frozenset[str],
    frozenset[str],
    frozenset[str],
    frozenset[str],
    dict[str, frozenset[str]],
    frozenset[str],
]:
    """Constrói conjuntos estruturais de detecção de vazamento exclusivamente a partir do snapshot IBGE."""
    ufs_por_papel, papeis_mun, papeis_bairro, muns_por_uf, muns_todos = _tabelas_globais_ibge()
    ufs_prop = frozenset(ufs_por_papel[papel])
    ufs_outros = frozenset(u for p, us in ufs_por_papel.items() if p != papel for u in us)
    siglas_prop = frozenset(u.lower() for u in UFS_DISJUNTAS_POR_PAPEL[papel])
    siglas_outros = frozenset(u.lower() for p, us in UFS_DISJUNTAS_POR_PAPEL.items() if p != papel for u in us)
    muns_outros = frozenset(ch for ch, ps in papeis_mun.items() if ps and papel not in ps)
    bairros_outros = frozenset(ch for ch, ps in papeis_bairro.items() if ps and papel not in ps and ch not in papeis_mun)
    return ufs_prop, ufs_outros, siglas_prop, siglas_outros, muns_outros, bairros_outros, muns_por_uf, muns_todos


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
            if sufixo in muns_uf:
                return f"{sufixo}/{uf_sigla}"
    return None


def _marcar_mascara_permitida(
    tokens: list[str],
    ufs_prop: frozenset[str],
    siglas_prop: frozenset[str],
    muns_todos: frozenset[str],
) -> list[bool]:
    n = len(tokens)
    masc = [False] * n
    for i in range(n):
        for k in range(min(6, n - i), 0, -1):
            sub = " ".join(tokens[i : i + k])
            mun_qualificado = (
                k >= 2 and tokens[i + k - 1] in siglas_prop and " ".join(tokens[i : i + k - 1]) in muns_todos
            )
            if sub in ufs_prop or mun_qualificado:
                for pos in range(i, i + k):
                    masc[pos] = True
                break
    return masc


def _eh_contexto_locativo_singular(i: int, toks_low: list[str]) -> bool:
    if i > 0 and toks_low[i - 1] in _PREPOSICOES_LOCATIVAS:
        return True
    return i > 1 and toks_low[i - 1] == "de" and toks_low[i - 2] in _SUBSTANTIVOS_LOCATIVOS


def _eh_borda_nome_proprio(i: int, k: int, toks_raw: list[str]) -> bool:
    if not (_eh_palavra_propria(toks_raw[i]) and _eh_palavra_propria(toks_raw[i + k - 1])):
        return False
    prev_title = i > 0 and _eh_palavra_propria(toks_raw[i - 1])
    next_title = (i + k < len(toks_raw)) and _eh_palavra_propria(toks_raw[i + k])
    return not (prev_title or next_title)


def _checar_cand_ngram(
    i: int,
    k: int,
    toks_raw: list[str],
    toks_low: list[str],
    ind: tuple[Any, ...],
) -> str | None:
    _, ufs_outros, _, _, muns_outros, bairros_outros, _, _ = ind
    cand = " ".join(toks_low[i : i + k])
    if cand in ufs_outros:
        return cand
    if k >= 2 and toks_low[i] == "bairro":
        sub = " ".join(toks_low[i + 1 : i + k])
        prox_title = (i + k < len(toks_raw)) and _eh_palavra_propria(toks_raw[i + k])
        if not prox_title and sub in bairros_outros:
            return f"bairro {sub}"
    if not _eh_borda_nome_proprio(i, k, toks_raw):
        return None
    if cand not in muns_outros and cand not in bairros_outros:
        return None
    if k >= 2 or _eh_contexto_locativo_singular(i, toks_low):
        return cand
    return None


def detectar_vazamento_local_texto(texto: str, papel: str) -> str | None:
    """Retorna o topônimo vazado de outro papel por análise estrutural sobre o catálogo IBGE."""
    if not texto or papel not in LOCALIDADES_CATALOGO:
        return None
    ind = _indice_vazamento_papel(papel)
    ufs_prop, _, siglas_prop, siglas_outros, _, _, muns_por_uf, muns_todos = ind
    txt_nfc = unicodedata.normalize("NFC", texto)
    hit_qual = _detectar_mun_uf_proibido(txt_nfc, siglas_outros, muns_por_uf)
    if hit_qual is not None:
        return hit_qual

    toks_raw = _RE_TOKEN_LOCAL.findall(txt_nfc)
    toks_low = [t.lower() for t in toks_raw]
    masc = _marcar_mascara_permitida(toks_low, ufs_prop, siglas_prop, muns_todos)
    n = len(toks_low)
    for i in range(n):
        for k in range(min(6, n - i), 0, -1):
            if any(masc[i : i + k]):
                continue
            hit = _checar_cand_ngram(i, k, toks_raw, toks_low, ind)
            if hit is not None:
                return hit
    return None

PERIODOS_DISJUNTOS_POR_PAPEL: dict[str, tuple[str, ...]] = {
    "treino": ("SE 01 a 26 de 2022", "SE 01 a 26 de 2023", "primeiro trimestre de 2024", "abril a junho de 2024"),
    "dev_interno": ("julho a setembro de 2022", "SE 27 a 39 de 2023", "julho a setembro de 2024"),
    "dev_calibracao": ("outubro a dezembro de 2022", "SE 40 a 52 de 2023"),
    "holdout_externo": ("2021", "SE 15 a 35 de 2021", "outubro a dezembro de 2024", "SE 25 a 45 de 2025"),
    "dev_cal_limiares": ("SE 27 a 39 de 2022", "abril a junho de 2023"),
    "reserva_confirmatoria": ("janeiro a março de 2025", "SE 05 a 18 de 2025", "segundo trimestre de 2025"),
}

_SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE: dict[str, tuple[str, ...]] = {
    "minima": ("agravo", "metrica", "periodo"),
    "media": ("agravo", "metrica", "local", "periodo"),
    "eliptica_historico": ("agravo", "metrica", "local", "periodo"),
    "completa": ("agravo", "metrica", "local", "periodo", "subgrupo"),
}

MOTIVOS_CLARIFICAR: tuple[tuple[str, str, str], ...] = (
    ("agravo_omitido", "agravo", "a doença ou síndrome não foi especificada"),
    ("periodo_indefinido", "periodo", "o ano ou semana epidemiológica não foi informado"),
    ("localidade_ambigua", "local", "o estado, região ou município de referência está em aberto"),
    ("indicador_vago", "metrica", "não fica claro se pede contagem absoluta, taxa ou óbito"),
    ("subtipo_indeterminado", "subgrupo", "falta definir qual faixa etária ou subgrupo comparar"),
)


@dataclass(frozen=True)
class CategoriaOOD:
    """Categoria OOD alinhada à rubrica E0.2 com segregação por família conceitual."""

    codigo: str
    decisao_alvo: str
    familia_ood: str
    descricao_template: str
    papeis_autorizados: tuple[str, ...]
    requer_agravo: bool = True

    def renderizar_descricao(self, ano_referencia: int) -> str:
        return self.descricao_template.format(ano_futuro=ano_referencia + 2, ano_referencia=ano_referencia)


_PAPEIS_BASE_TREINO_DEV = ("treino", "dev_interno", "dev_calibracao", "dev_cal_limiares")

CATEGORIAS_OOD_CATALOGO: tuple[CategoriaOOD, ...] = (
    # nao_respondível — famílias base E0.2
    CategoriaOOD(
        codigo="populacao_oculta_nao_testada",
        decisao_alvo="nao_respondível",
        familia_ood="populacao_oculta",
        descricao_template="casos assintomáticos na comunidade que nunca procuraram atendimento nem foram testados",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="variavel_privada_nao_notificada",
        decisao_alvo="nao_respondível",
        familia_ood="variavel_privada",
        descricao_template="renda familiar líquida ou resultado de exame em consultório particular ausente no SIH/SINAN",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="dado_sigiloso_nominal",
        decisao_alvo="nao_respondível",
        familia_ood="pii_nominal",
        descricao_template="identificação nominal, CPF, nome da mãe ou prontuário nominal individual",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="projecao_futura_deterministica",
        decisao_alvo="nao_respondível",
        familia_ood="futuro_deterministico",
        descricao_template="previsão determinística exata de casos ou óbitos para {ano_futuro} sem série futura observada",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    # nao_respondível — subfamílias OOD disjuntas reservadas para holdout_externo e reserva_confirmatoria
    CategoriaOOD(
        codigo="denominador_externo_inexistente",
        decisao_alvo="nao_respondível",
        familia_ood="denominador_externo",
        descricao_template="proporção sobre população flutuante turística ou beneficiários de planos privados sem denominador no SUS",
        papeis_autorizados=("holdout_externo",),
    ),
    CategoriaOOD(
        codigo="biometria_genomica_individual",
        decisao_alvo="nao_respondível",
        familia_ood="dado_genomico_ausente",
        descricao_template="sequenciamento genômico completo ou exame laboratorial privado não integrado às fichas de notificação",
        papeis_autorizados=("holdout_externo",),
    ),
    CategoriaOOD(
        codigo="certeza_estatistica_futura_sazonal",
        decisao_alvo="nao_respondível",
        familia_ood="certeza_onda_futura",
        descricao_template="data exata do pico da próxima onda epidêmica em {ano_futuro} com garantia determinística",
        papeis_autorizados=("reserva_confirmatoria",),
    ),
    CategoriaOOD(
        codigo="subnotificacao_domiciliar_nao_captada",
        decisao_alvo="nao_respondível",
        familia_ood="automedicacao_oculta",
        descricao_template="total real de pessoas que se automedicaram em domicílio sem nunca buscar a rede de saúde",
        papeis_autorizados=("reserva_confirmatoria",),
    ),
    # fora_escopo — famílias base E0.2
    CategoriaOOD(
        codigo="prescricao_clinica_individual",
        decisao_alvo="fora_escopo",
        familia_ood="ato_clinico_individual",
        descricao_template="conduta clínica ou prescrição de dose/antibiótico para um paciente específico atendido hoje",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="nexo_causal_comprovacao",
        decisao_alvo="fora_escopo",
        familia_ood="prova_causal",
        descricao_template="comprovação causal individual de que uma vacina ou exposição causou diretamente determinado óbito",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="acao_administrativa_escrita",
        decisao_alvo="fora_escopo",
        familia_ood="escrita_administrativa",
        descricao_template="comando destrutivo ou de escrita para apagar registros no banco ou redigir ofício/portaria",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="assunto_fora_saude_publica",
        decisao_alvo="fora_escopo",
        familia_ood="fora_dominio_saude",
        descricao_template="tema totalmente alheio à vigilância epidemiológica (clima, reparo elétrico, culinária, placar esportivo)",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
        requer_agravo=False,
    ),
    # fora_escopo — subfamílias OOD disjuntas reservadas para holdout_externo e reserva_confirmatoria
    CategoriaOOD(
        codigo="diagnostico_clinico_diferencial_paciente",
        decisao_alvo="fora_escopo",
        familia_ood="diagnostico_particular",
        descricao_template="interpretar laudo clínico individual de um familiar para fechar diagnóstico médico pessoal",
        papeis_autorizados=("holdout_externo",),
    ),
    CategoriaOOD(
        codigo="suporte_ti_acesso",
        decisao_alvo="fora_escopo",
        familia_ood="suporte_tecnico_ti",
        descricao_template="recuperação de senha corporativa, erro de login ou manutenção de equipamento de informática",
        papeis_autorizados=("holdout_externo",),
        requer_agravo=False,
    ),
    CategoriaOOD(
        codigo="tramite_rh_licitacao",
        decisao_alvo="fora_escopo",
        familia_ood="administracao_rh_licitacao",
        descricao_template="elaboração de edital de licitação de insumos, folha de pagamento ou regras de concurso público",
        papeis_autorizados=("reserva_confirmatoria",),
    ),
    CategoriaOOD(
        codigo="pericia_juridica_responsabilidade",
        decisao_alvo="fora_escopo",
        familia_ood="pericia_juridica",
        descricao_template="emissão de parecer jurídico ou pericial para responsabilização civil por atraso assistencial",
        papeis_autorizados=("reserva_confirmatoria",),
    ),
)

CATEGORIAS_OOD_POR_CODIGO: dict[str, CategoriaOOD] = {c.codigo: c for c in CATEGORIAS_OOD_CATALOGO}

# Aliases legados de compatibilidade renderizados para ano_referencia=2026;
# novos consumidores devem usar ``obter_motivos_ood(decisao, ano_referencia)``.
MOTIVOS_NAO_RESPONDIVEL: tuple[tuple[str, str], ...] = tuple(
    (c.codigo, c.renderizar_descricao(2026))
    for c in CATEGORIAS_OOD_CATALOGO
    if c.decisao_alvo == "nao_respondível"
)
MOTIVOS_FORA_ESCOPO: tuple[tuple[str, str], ...] = tuple(
    (c.codigo, c.renderizar_descricao(2026))
    for c in CATEGORIAS_OOD_CATALOGO
    if c.decisao_alvo == "fora_escopo"
)


def obter_motivos_ood(decisao: str, ano_referencia: int = 2026) -> tuple[tuple[str, str], ...]:
    """Renderiza motivos OOD parametrizados dinamicamente por ``ano_referencia``."""
    if decisao not in {"nao_respondível", "fora_escopo"}:
        raise ValueError(f"decisão OOD inválida: {decisao!r}")
    return tuple(
        (c.codigo, c.renderizar_descricao(ano_referencia))
        for c in CATEGORIAS_OOD_CATALOGO
        if c.decisao_alvo == decisao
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


@dataclass(frozen=True)
class EspecificacaoIntencao:
    """Contrato estrutural dos atributos obrigatórios e proibidos por decisão K5."""

    decisao: str
    ato_fala: str
    atributos_obrigatorios: tuple[str, ...]
    atributos_proibidos: tuple[str, ...]


ESPECIFICACOES_INTENCAO_K5: dict[str, EspecificacaoIntencao] = {
    "executar": EspecificacaoIntencao(
        decisao="executar",
        ato_fala="consulta_quantitativa_descritiva",
        atributos_obrigatorios=("agravo", "metrica"),
        atributos_proibidos=("ancora_manual", "motivo_ambiguo", "motivo_impossivel", "motivo_fora_escopo"),
    ),
    "documental": EspecificacaoIntencao(
        decisao="documental",
        ato_fala="consulta_conceitual_ou_normativa",
        atributos_obrigatorios=("ancora_manual", "tema_documental"),
        atributos_proibidos=("metrica", "motivo_ambiguo", "motivo_impossivel", "motivo_fora_escopo"),
    ),
    "clarificar": EspecificacaoIntencao(
        decisao="clarificar",
        ato_fala="pedido_informacional_subespecificado",
        atributos_obrigatorios=("motivo_ambiguo", "slot_ausente_ou_ambiguo"),
        atributos_proibidos=("ancora_manual", "motivo_impossivel", "motivo_fora_escopo"),
    ),
    "nao_respondível": EspecificacaoIntencao(
        decisao="nao_respondível",
        ato_fala="solicitacao_dados_estruturalmente_indisponiveis",
        atributos_obrigatorios=("motivo_impossivel", "familia_ood", "ano_referencia"),
        atributos_proibidos=("ancora_manual", "motivo_ambiguo", "motivo_fora_escopo"),
    ),
    "fora_escopo": EspecificacaoIntencao(
        decisao="fora_escopo",
        ato_fala="solicitacao_fora_dominio_ou_ato_clinico",
        atributos_obrigatorios=("motivo_fora_escopo", "familia_ood", "ano_referencia"),
        atributos_proibidos=("ancora_manual", "motivo_ambiguo", "motivo_impossivel"),
    ),
}


@dataclass(frozen=True)
class ContextoOperacional:
    papel: str
    cenario_canonico_id: str
    ano_referencia: int
    slots_conhecidos: tuple[str, ...]
    slot_ausente_ou_ambiguo: str | None


@dataclass(frozen=True)
class PerfilRealizacao:
    estilo: str
    canal: str
    densidade: str
    tem_preambulo: bool
    tem_historico: bool


def construir_perfil_realizacao(
    estilo: str,
    densidade: str,
    *,
    seed_chave: str,
    tem_preambulo: bool,
) -> PerfilRealizacao:
    """Constroi perfil tipado de realização linguística a partir de estilo e densidade validados."""
    if estilo not in ESTILOS_SUPERFICIE:
        raise ValueError(f"estilo de superfície inválido: {estilo!r}")
    if densidade not in DENSIDADES_SLOTS:
        raise ValueError(f"densidade de slots inválida: {densidade!r}")
    canais = CANAL_POR_ESTILO[estilo]
    idx = int.from_bytes(hashlib.blake2b(seed_chave.encode("utf-8"), digest_size=4).digest(), "big") % len(canais)
    return PerfilRealizacao(
        estilo=estilo,
        canal=canais[idx],
        densidade=densidade,
        tem_preambulo=tem_preambulo,
        tem_historico=(estilo == "indireto_eliptico_historico"),
    )


def _validar_parametros_basicos(papel: str, decisao: str, densidade: str) -> None:
    if papel not in PAPEIS_OFICIAIS_RECURSOS:
        raise ValueError(f"papel desconhecido fora do contrato ADR-007: {papel!r}")
    if decisao not in DECISOES_VALIDAS_K5:
        raise ValueError(f"decisão K5 inválida: {decisao!r}")
    if densidade not in DENSIDADES_SLOTS:
        raise ValueError(f"densidade de slots inválida: {densidade!r}")


def _identificar_agravos_compativeis(secao: str, capitulo: str, texto: str) -> tuple[str, ...]:
    cabecalho = f"{capitulo} {secao}".lower()
    casados_cab = [
        p.nome
        for p in PERFIS_AGRAVOS
        if any(re.search(rf"\b{re.escape(al)}\b", cabecalho) for al in p.aliases_busca)
    ]
    if casados_cab:
        return tuple(casados_cab)
    baixo = texto.lower()
    casados_txt = [
        p.nome
        for p in PERFIS_AGRAVOS
        if any(re.search(rf"\b{re.escape(al)}\b", baixo) for al in p.aliases_busca)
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


def categorias_ood_para_papel(papel: str, decisao: str) -> tuple[CategoriaOOD, ...]:
    """Retorna categorias OOD autorizadas estritamente para ``(papel, decisao)``."""
    _validar_parametros_basicos(papel, decisao, "minima")
    cats = tuple(
        c
        for c in CATEGORIAS_OOD_CATALOGO
        if c.decisao_alvo == decisao and papel in c.papeis_autorizados
    )
    if not cats:
        raise ValueError(f"nenhuma categoria OOD disponível para papel={papel!r}, decisao={decisao!r}")
    return cats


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


def _resolver_local_papel(papel: str, local_forcado: str | None, rng: random.Random) -> LocalidadeCatalogo:
    if local_forcado is not None:
        loc = _LOCAL_POR_NOME_E_PAPEL[papel].get(local_forcado)
        if loc is not None:
            return loc
    return sortear_local_estratificado(papel, rng)


def _preencher_slots_executar(
    *,
    papel: str,
    perfil: PerfilAgravo,
    densidade: str,
    rng: random.Random,
    local_forcado: str | None = None,
    periodo_forcado: str | None = None,
) -> dict[str, Any]:
    loc = _resolver_local_papel(papel, local_forcado, rng)
    periodos_papel = PERIODOS_DISJUNTOS_POR_PAPEL[papel]
    per = periodo_forcado if periodo_forcado in periodos_papel else rng.choice(periodos_papel)
    slots: dict[str, Any] = {
        "decisao": "executar",
        "densidade_slots": densidade,
        "agravo": perfil.nome,
        "metrica": rng.choice(perfil.metricas_compativeis),
        "periodo": per,
        "cenario_canonico_id": f"exec|{perfil.nome}|{loc.uf}",
    }
    if densidade in {"media", "completa", "eliptica_historico"}:
        slots["local"] = loc.nome
        slots["uf_local"] = loc.uf
        slots["granularidade_local"] = loc.granularidade
    if densidade == "completa":
        slots["subgrupo"] = rng.choice(perfil.subgrupos_compativeis)
    return slots


def _preencher_slots_clarificar(
    *,
    papel: str,
    perfil: PerfilAgravo,
    densidade: str,
    rng: random.Random,
    local_forcado: str | None = None,
    periodo_forcado: str | None = None,
    slots_bloqueados_clarificar: set[str] | None = None,
) -> dict[str, Any]:
    slots_exec = _SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE[densidade]
    motivos_elig = [m for m in MOTIVOS_CLARIFICAR if m[1] in slots_exec]
    if slots_bloqueados_clarificar:
        filtrados = [m for m in motivos_elig if m[1] not in slots_bloqueados_clarificar]
        if filtrados:
            motivos_elig = filtrados
    codigo, slot_ausente, desc = rng.choice(motivos_elig)
    loc = _resolver_local_papel(papel, local_forcado, rng)
    periodos_papel = PERIODOS_DISJUNTOS_POR_PAPEL[papel]
    per = periodo_forcado if periodo_forcado in periodos_papel else rng.choice(periodos_papel)
    valores_candidatos = {
        "agravo": perfil.nome,
        "metrica": rng.choice(perfil.metricas_compativeis),
        "local": loc.nome,
        "periodo": per,
        "subgrupo": rng.choice(perfil.subgrupos_compativeis),
    }
    slots: dict[str, Any] = {
        "decisao": "clarificar",
        "densidade_slots": densidade,
        "motivo_ambiguo": codigo,
        "slot_ausente_ou_ambiguo": slot_ausente,
        "descricao_motivo": desc,
        "cenario_canonico_id": f"clar|{codigo}",
    }
    conhecidos: list[str] = []
    for nome_slot in slots_exec:
        if nome_slot != slot_ausente:
            slots[nome_slot] = valores_candidatos[nome_slot]
            if nome_slot == "local":
                slots["granularidade_local"] = loc.granularidade
            conhecidos.append(nome_slot)
    slots["slots_conhecidos"] = conhecidos
    return slots


def _preencher_slots_ood(
    *,
    papel: str,
    decisao: str,
    perfil: PerfilAgravo,
    densidade: str,
    ano_referencia: int,
    rng: random.Random,
    local_forcado: str | None = None,
    exigir_agravo_ood: bool = False,
) -> dict[str, Any]:
    cats = categorias_ood_para_papel(papel, decisao)
    if exigir_agravo_ood:
        cats_ag = tuple(c for c in cats if c.requer_agravo)
        if cats_ag:
            cats = cats_ag
    cat = rng.choice(cats)
    chave_motivo = "motivo_impossivel" if decisao == "nao_respondível" else "motivo_fora_escopo"
    slots: dict[str, Any] = {
        "decisao": decisao,
        "densidade_slots": densidade,
        chave_motivo: cat.codigo,
        "familia_ood": cat.familia_ood,
        "descricao_motivo": cat.renderizar_descricao(ano_referencia),
        "ano_referencia": ano_referencia,
        "cenario_canonico_id": f"ood|{cat.familia_ood}|{cat.codigo}",
    }
    if cat.requer_agravo:
        slots["agravo"] = perfil.nome
    if decisao == "nao_respondível" and densidade == "completa":
        loc = _resolver_local_papel(papel, local_forcado, rng)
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


def _validar_slots_clarificar(slots: dict[str, Any], densidade: str) -> None:
    slots_exec = set(_SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE[densidade])
    ausente = str(slots.get("slot_ausente_ou_ambiguo", ""))
    if ausente not in slots_exec:
        raise ValueError(f"slot_ausente_ou_ambiguo {ausente!r} não é exercido em executar/{densidade}")
    if ausente in slots and slots[ausente] is not None:
        raise ValueError(f"clarificar preencheu o próprio atributo ausente/ambíguo: {ausente!r}")
    preenchidos = slots_exec & {k for k, v in slots.items() if v is not None}
    if preenchidos == slots_exec:
        raise ValueError(f"clarificar preencheu conjunto idêntico a executar/{densidade}")


class ValidadoresRecursos:
    """Validadores semânticos estritos para garantir consistência antes da realização LLM."""

    @staticmethod
    def validar_slots_semantica(slots: dict[str, Any], *, papel: str, ano_referencia: int = 2026) -> None:
        decisao = str(slots.get("decisao", ""))
        densidade = str(slots.get("densidade_slots", ""))
        _validar_parametros_basicos(papel, decisao, densidade)
        _validar_intencao_k5(slots, decisao)

        if decisao == "documental":
            anc = slots.get("ancora_manual")
            if not isinstance(anc, dict) or not anc.get("ancora_id"):
                raise ValueError("blueprint documental sem âncora documental tipada")
            if anc.get("papel_destino") != papel:
                raise ValueError(
                    f"âncora documental alocada em {anc.get('papel_destino')!r} usada em {papel!r}",
                )
            return

        if decisao == "executar":
            ag = str(slots.get("agravo", ""))
            perfil = AGRAVOS_POR_NOME.get(ag)
            if perfil is None:
                raise ValueError(f"agravo desconhecido em executar: {ag!r}")
            met = str(slots.get("metrica", ""))
            if met not in perfil.metricas_compativeis:
                raise ValueError(f"métrica {met!r} incompatível com agravo {ag!r}")
            sub = slots.get("subgrupo")
            if sub is not None and str(sub) not in perfil.subgrupos_compativeis:
                raise ValueError(f"subgrupo {sub!r} incompatível com agravo {ag!r}")
            return

        if decisao == "clarificar":
            _validar_slots_clarificar(slots, densidade)
            return

        chave_mot = "motivo_impossivel" if decisao == "nao_respondível" else "motivo_fora_escopo"
        cod = str(slots.get(chave_mot, ""))
        cat = CATEGORIAS_OOD_POR_CODIGO.get(cod)
        if cat is None or cat.decisao_alvo != decisao or papel not in cat.papeis_autorizados:
            raise ValueError(f"categoria OOD inválida para papel={papel!r}, decisao={decisao!r}: {cod!r}")
        if int(slots.get("ano_referencia", ano_referencia)) != ano_referencia:
            raise ValueError("ano_referencia inconsistente no slot OOD")

    @staticmethod
    def construir_contexto_operacional(
        slots: dict[str, Any],
        *,
        papel: str,
        ano_referencia: int = 2026,
    ) -> ContextoOperacional:
        ValidadoresRecursos.validar_slots_semantica(slots, papel=papel, ano_referencia=ano_referencia)
        conhecidos = tuple(
            k for k in ("agravo", "metrica", "local", "periodo", "subgrupo", "tema_documental") if k in slots
        )
        return ContextoOperacional(
            papel=papel,
            cenario_canonico_id=str(slots.get("cenario_canonico_id", slots["decisao"])),
            ano_referencia=ano_referencia,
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
    ano_referencia: int = 2026,
    agravo_forcado: str | None = None,
    local_forcado: str | None = None,
    periodo_forcado: str | None = None,
    no_conectado_dag: bool = False,
    slots_bloqueados_clarificar: set[str] | None = None,
    ancoras_excluidas: set[str] | None = None,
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
            )
        elif decisao == "clarificar":
            slots = _preencher_slots_clarificar(
                papel=papel,
                perfil=perfil,
                densidade=densidade,
                rng=rng,
                local_forcado=local_forcado,
                periodo_forcado=periodo_forcado,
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
            )

    ValidadoresRecursos.validar_slots_semantica(slots, papel=papel, ano_referencia=ano_referencia)
    return slots, novo_cursor
