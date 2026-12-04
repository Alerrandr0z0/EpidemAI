"""Carregador canônico, proveniência criptográfica e família documental dos manuais 2024 (ADR-007)."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

_CABECALHOS_EDITORIAIS = frozenset(
    {
        "MINISTERIO DA SAUDE",
        "GUIA DE VIGILANCIA EM SAUDE",
        "GUIA DE VIGILANCIA INTEGRADA DA COVID-19, INFLUENZA E OUTROS VIRUS RESPIRATORIOS DE IMPORTANCIA EM SAUDE PUBLICA",
        "EDICAO CIENTIFICA",
        "ASSESSORIA EDITORIAL",
        "PONTOS FOCAIS",
        "COLABORACAO",
        "ORGANIZACAO",
        "ELABORACAO",
        "EDITORIA TECNICO-CIENTIFICA",
        "DIAGRAMACAO",
        "REVISAO",
        "NORMALIZACAO",
        "FICHA CATALOGRAFICA",
        "SUMARIO",
        "AGRADECIMENTOS",
        "LISTA DE SIGLAS",
        "REFERENCIAS",
        "ATENCAO",
        "OBSERVACAO",
        "IMPORTANTE",
        "EQUIPE DE COLABORADORES",
    }
)

_SUBSECOES_GENERICAS = frozenset(
    {
        "CONCEITO",
        "OBJETIVO",
        "OBJETIVOS",
        "DESCRICAO",
        "CARACTERISTICAS GERAIS",
        "AGENTE ETIOLOGICO",
        "AGENTES ETIOLOGICOS",
        "RESERVATORIO",
        "MODO DE TRANSMISSAO",
        "PERIODO DE INCUBACAO",
        "PERIODO DE LATENCIA CLINICA",
        "PERIODO DE TRANSMISSIBILIDADE",
        "SUSCETIBILIDADE",
        "SUSCETIBILIDADE E IMUNIDADE",
        "SUSCETIBILIDADE, VULNERABILIDADE E IMUNIDADE",
        "MANIFESTACOES CLINICAS",
        "DIAGNOSTICO",
        "DIAGNOSTICO LABORATORIAL",
        "DIAGNOSTICO DIFERENCIAL",
        "LABORATORIAL",
        "DIFERENCIAL",
        "TRATAMENTO",
        "VIGILANCIA EPIDEMIOLOGICA",
        "DEFINICAO DE CASO",
        "CASO SUSPEITO",
        "CASO CONFIRMADO",
        "NOTIFICACAO",
        "INVESTIGACAO EPIDEMIOLOGICA",
        "MEDIDAS DE PREVENCAO E CONTROLE",
        "ESTRATEGIAS",
        "COMPLICACOES",
        "VETORES",
    }
)

_RE_MARCADOR_NORMATIVO = re.compile(
    r"\b(?:caso suspeito|caso confirmado|defini[cç][aã]o|crit[eé]rio|notifica[cç][aã]o imediata|"
    r"per[ií]odo de incuba[cç][aã]o|transmissibilidade|profilaxia|isolamento|quimioprofilaxia|"
    r"esquema|diagn[oó]stico|coleta de amostra|contraindica[cç][oõ]es)\b",
    flags=re.IGNORECASE,
)

_RE_BIBLIOGRAFIA = re.compile(
    r"(?:\b(?:dispon[ií]vel em:|acesso em:|http[s]?://|isbn|vol\.|v\.\s*\d+|cap\.\s*\d+|p\.\s*\d+)|"
    r"(?:^|\s)\(\s*org\.\s*\)|"
    r"(?-i:^[A-ZÀ-Ú]{2,}[,\.]\s+[A-ZÀ-Ú])|"
    r"\b(?:elsevier|bras[ií]lia:\s*minist[eé]rio)\b)",
    flags=re.IGNORECASE,
)

FONTES_MARKDOWN_OBRIGATORIAS_2024 = frozenset(
    {"gvs_v1_2024", "gvs_v2_2024", "gvs_v3_2024", "guia_vigilancia_integrada_2024"}
)


def _ascii_upper(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    sem_acentos = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", sem_acentos).upper().strip()


def _slug_canonico(texto: str) -> str:
    base = _ascii_upper(texto).lower()
    slug = re.sub(r"[^a-z0-9]+", "_", base).strip("_")
    return slug[:64] or "geral"


def _limpar_cabecalho_md(linha: str) -> str:
    sem_md = re.sub(r"^[#}\`\*\s\x08]+", "", linha)
    sem_md = re.sub(r"[:\x08\s]+$", "", sem_md)
    return re.sub(r"\s+", " ", sem_md).strip()


def _eh_cabecalho_ignorado(titulo: str) -> bool:
    if len(titulo) < 4 or titulo.isdigit():
        return True
    upper = _ascii_upper(titulo)
    if upper in _CABECALHOS_EDITORIAIS:
        return True
    if upper.startswith(("QUADRO ", "TABELA ", "FIGURA ", "FONTE ", "2017 ", "2024 ")):
        return True
    if "MINISTERIO DA SAUDE" in upper and len(upper) <= 45:
        return True
    return False


def _registrar_cabecalho(linha: str, capitulo_atual: str, secao_atual: str) -> tuple[str, str]:
    titulo = _limpar_cabecalho_md(linha)
    if _eh_cabecalho_ignorado(titulo):
        return capitulo_atual, secao_atual
    upper = _ascii_upper(titulo)
    secao_nova = titulo
    cap_novo = capitulo_atual
    is_subsecao = (
        upper in _SUBSECOES_GENERICAS
        or re.match(r"^\d+(?:\.\d+)+\s", upper) is not None
        or len(titulo) <= 22
        and upper.endswith(("LOGICO", "GICA", "TRATAMENTO", "DIAGNOSTICO"))
    )
    if not is_subsecao and len(titulo) >= 5:
        cap_novo = titulo
    return cap_novo, secao_nova


def _montar_bloco_acervo(
    *,
    fonte_id: str,
    sha256_fonte: str,
    bloco: list[str],
    inicio_linha: int,
    fim_linha: int,
    capitulo: str,
    secao: str,
) -> dict[str, Any]:
    texto_nfc = unicodedata.normalize("NFC", " ".join(bloco))
    digest = hashlib.sha256(texto_nfc.encode("utf-8")).hexdigest()[:16]
    cap_slug = _slug_canonico(capitulo)
    sec_slug = _slug_canonico(secao)
    if sec_slug == cap_slug or sec_slug == "geral":
        secao_can = cap_slug
    else:
        secao_can = f"{cap_slug}__{sec_slug}"
    return {
        "ancora_id": f"{fonte_id}_{digest}",
        "fonte_id": fonte_id,
        "sha256_fonte": sha256_fonte,
        "capitulo": capitulo,
        "secao": secao,
        "secao_canonica": secao_can,
        "familia_documental": f"{fonte_id}|{secao_can}",
        "texto": texto_nfc,
        "linha_inicio": inicio_linha,
        "linha_fim": fim_linha,
    }


def _descarregar_buf_se_valido(
    blocos: list[dict[str, Any]],
    buf: list[str],
    *,
    fonte_id: str,
    sha256_fonte: str,
    inicio_linha: int,
    fim_linha: int,
    capitulo: str,
    secao: str,
) -> list[str]:
    if buf and len(" ".join(buf)) >= 80:
        blocos.append(
            _montar_bloco_acervo(
                fonte_id=fonte_id,
                sha256_fonte=sha256_fonte,
                bloco=buf,
                inicio_linha=inicio_linha,
                fim_linha=fim_linha,
                capitulo=capitulo,
                secao=secao,
            ),
        )
    return []


def _carregar_fonte_unica(fonte: dict[str, Any], raiz: Path) -> list[dict[str, Any]]:
    md_info = fonte.get("markdown")
    if not isinstance(md_info, dict):
        return []
    caminho = raiz / md_info["path"]
    if caminho.is_symlink() or not caminho.is_file():
        raise ValueError(f"arquivo markdown inválido ou ausente: {md_info['path']}")
    if raiz.resolve() not in caminho.resolve().parents:
        raise ValueError(f"caminho markdown fora da raiz: {md_info['path']}")
    raw = caminho.read_bytes()
    sha_real = hashlib.sha256(raw).hexdigest()
    if sha_real != md_info["sha256"]:
        raise ValueError(f"SHA-256 divergente no manual: {md_info['path']}")

    linhas = raw.decode("utf-8").replace("\r\n", "\n").split("\n")
    blocos: list[dict[str, Any]] = []
    buf: list[str] = []
    inicio_linha = 1
    fonte_id = str(fonte["fonte_id"])
    capitulo_atual = str(fonte.get("titulo") or fonte_id)
    secao_atual = capitulo_atual

    for idx, linha in enumerate(linhas, start=1):
        if linha.lstrip().startswith("#"):
            buf = _descarregar_buf_se_valido(
                blocos,
                buf,
                fonte_id=fonte_id,
                sha256_fonte=sha_real,
                inicio_linha=inicio_linha,
                fim_linha=idx - 1,
                capitulo=capitulo_atual,
                secao=secao_atual,
            )
            capitulo_atual, secao_atual = _registrar_cabecalho(linha, capitulo_atual, secao_atual)
            continue
        limpa = re.sub(r"[#*_`|]+", " ", linha).strip()
        if limpa:
            if not buf:
                inicio_linha = idx
            buf.append(limpa)
        else:
            buf = _descarregar_buf_se_valido(
                blocos,
                buf,
                fonte_id=fonte_id,
                sha256_fonte=sha_real,
                inicio_linha=inicio_linha,
                fim_linha=idx - 1,
                capitulo=capitulo_atual,
                secao=secao_atual,
            )
    _descarregar_buf_se_valido(
        blocos,
        buf,
        fonte_id=fonte_id,
        sha256_fonte=sha_real,
        inicio_linha=inicio_linha,
        fim_linha=len(linhas),
        capitulo=capitulo_atual,
        secao=secao_atual,
    )
    return blocos


def _validar_fontes_oficiais_manifesto(
    manifesto: dict[str, Any],
    paragrafos: list[dict[str, Any]],
) -> None:
    fontes = manifesto.get("fontes", [])
    if not isinstance(fontes, list) or not fontes:
        raise ValueError("manifesto de fontes vazio ou inválido")
    presentes = {
        str(f.get("fonte_id"))
        for f in fontes
        if isinstance(f, dict) and isinstance(f.get("markdown"), dict)
    }
    faltantes = sorted(FONTES_MARKDOWN_OBRIGATORIAS_2024 - presentes)
    if faltantes:
        raise ValueError(f"fontes Markdown obrigatórias ausentes em fontes.json: {faltantes}")
    if not paragrafos:
        raise ValueError("nenhum bloco informativo extraído do acervo 2024")


def carregar_paragrafos_acervo_2024(
    fontes_json: Path,
    raiz: Path,
    *,
    exigir_fontes_oficiais: bool = True,
) -> list[dict[str, Any]]:
    """Valida SHA-256 dos 4 manuais 2024 em ``fontes.json`` e extrai blocos com seção/família estável."""
    fontes_json, raiz = Path(fontes_json), Path(raiz)
    manifesto = json.loads(fontes_json.read_text(encoding="utf-8"))
    paragrafos: list[dict[str, Any]] = []
    for fonte in manifesto.get("fontes", []):
        paragrafos.extend(_carregar_fonte_unica(fonte, raiz))
    if exigir_fontes_oficiais:
        _validar_fontes_oficiais_manifesto(manifesto, paragrafos)
    return paragrafos


def classificar_elegibilidade_bloco(texto: str, *, min_chars: int = 120) -> tuple[bool, str | None]:
    """Avalia elegibilidade do bloco preservando definições normativas curtas (80..119 chars)."""
    norm = unicodedata.normalize("NFC", texto).strip()
    if norm.endswith(":") or norm.lower().startswith(
        (
            "tabela ",
            "quadro ",
            "figura ",
            "fonte:",
            "ministério da saúde",
            "equipe ",
            "grupo técnico",
            "elaboração, ",
            "brasil. ministério da saúde",
        ),
    ):
        return False, "cabecalho_ou_legenda"
    if _RE_BIBLIOGRAFIA.search(norm) or "\\ \\" in norm or "endereço para" in norm.lower() or "-----" in norm:
        return False, "bibliografia_ou_formulario"
    palavras = len(norm.split())
    if len(norm) >= min_chars and palavras >= 22:
        return True, None
    if len(norm) >= 80 and palavras >= 12 and _RE_MARCADOR_NORMATIVO.search(norm):
        return True, None
    return False, "curto_sem_marcador_normativo"


def auditar_filtragem_acervo_2024(
    fontes_json: Path = Path("data/dataset_analitico/nlu_unificado/v7/fontes.json"),
    raiz: Path = Path("."),
    *,
    min_chars: int = 120,
) -> dict[str, Any]:
    """Audita quantos blocos são retidos ou descartados por fonte, seção e motivo."""
    brutos = carregar_paragrafos_acervo_2024(fontes_json, raiz)
    por_fonte: dict[str, Counter[str]] = {}
    motivos_descarte: Counter[str] = Counter()
    familias_retidas: set[str] = set()
    curtos_salvos = 0

    for b in brutos:
        fid = str(b["fonte_id"])
        cnt = por_fonte.setdefault(fid, Counter())
        cnt["brutos"] += 1
        ok, motivo = classificar_elegibilidade_bloco(str(b["texto"]), min_chars=min_chars)
        if ok:
            cnt["retidos"] += 1
            familias_retidas.add(str(b["familia_documental"]))
            if len(str(b["texto"])) < min_chars:
                curtos_salvos += 1
        else:
            cnt["descartados"] += 1
            if motivo:
                motivos_descarte[motivo] += 1

    return {
        "total_brutos": len(brutos),
        "total_retidos": sum(c["retidos"] for c in por_fonte.values()),
        "total_descartados": sum(c["descartados"] for c in por_fonte.values()),
        "definicoes_curtas_preservadas": curtos_salvos,
        "familias_documentais_retidas": len(familias_retidas),
        "por_fonte": {k: dict(v) for k, v in por_fonte.items()},
        "motivos_descarte": dict(motivos_descarte),
    }
