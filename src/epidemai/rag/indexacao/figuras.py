"""Recuperação de texto vetorial nativo em figuras/fluxogramas perdidos pelo Docling."""
from __future__ import annotations

import logging
from pathlib import Path
import re
import subprocess
import unicodedata

log = logging.getLogger(__name__)

_MARCADOR_IMAGEM = "<!-- image -->"

_LIGADURAS = str.maketrans({
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
})

_RE_CONTROLE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad]")
_RE_HEADING_INICIAL = re.compile(r"^#+\s*")
_RE_BOILERPLATE = re.compile(
    r"^(?:minist[ée]rio\s+da\s+sa[úu]de(?:\s*\|\s*guia\s+de\s+vigil[âa]ncia\s+em\s+sa[úu]de)?|"
    r"guia\s+de\s+vigil[âa]ncia\s+em\s+sa[úu]de|"
    r"secretaria\s+de\s+vigil[âa]ncia\s+em\s+sa[úu]de.*|"
    r"vigil[âa]ncia\s+integrada\s+da\s+covid-19.*|"
    r"\d{1,4})$",
    re.I,
)
_RE_MARCA_DAGUA = re.compile(r"^[A-Z](?:\s+[A-Z]){2,}$")


def extrair_paginas_texto(pdf: Path) -> list[str]:
    """Extrai o texto nativo por página em ordem de leitura via ``pdftotext``."""
    try:
        proc = subprocess.run(
            ["pdftotext", str(pdf), "-"],
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError) as exc:
        log.warning("falha ao executar pdftotext em %s: %s", pdf, exc)
        return []
    if proc.returncode != 0:
        log.warning("pdftotext retornou código %d para %s", proc.returncode, pdf)
        return []
    return proc.stdout.decode("utf-8", "replace").split("\f")


def _normalizar_texto_pdf(texto: str) -> str:
    return _RE_CONTROLE.sub("", (texto or "").translate(_LIGADURAS))


def _norm_chave(texto: str) -> str:
    s = unicodedata.normalize("NFD", _normalizar_texto_pdf(texto))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _eh_ruido_pagina(linha: str) -> bool:
    s = linha.strip()
    if not s:
        return True
    if _RE_BOILERPLATE.match(s):
        return True
    return bool(_RE_MARCA_DAGUA.match(s))


def _sanitizar_linha_recuperada(linha: str) -> str:
    limpa = _normalizar_texto_pdf(linha).strip()
    return _RE_HEADING_INICIAL.sub("", limpa).strip()


def _localizar_pagina(
    lines: list[str],
    idx: int,
    norm_pages: list[str],
    last_page: int,
) -> int | None:
    offsets = (-1, -2, 1, 2, -3, 3, -4, 4, -5, 5)
    inicio = max(0, last_page - 2)
    for off in offsets:
        j = idx + off
        if not (0 <= j < len(lines)):
            continue
        cand = re.sub(r"^[#>*\-\s`|]+", "", lines[j]).strip()
        if _MARCADOR_IMAGEM in cand:
            continue
        chave = _norm_chave(cand)[:55]
        if len(chave) < 18:
            continue
        for pi in range(inicio, len(norm_pages)):
            if chave in norm_pages[pi]:
                return pi
    return None


def _extrair_linhas_ausentes(page_text: str, md_win_norm: str) -> list[str]:
    ausentes: list[str] = []
    for raw in page_text.splitlines():
        limpa = _sanitizar_linha_recuperada(raw)
        if _eh_ruido_pagina(limpa):
            continue
        ns = _norm_chave(limpa)
        if len(ns) < 3:
            continue
        if ns in md_win_norm or (len(ns) >= 28 and ns[:28] in md_win_norm):
            continue
        ausentes.append(limpa)
    return ausentes


def recuperar_texto_figuras(
    md: str,
    pdf: Path | None = None,
    *,
    paginas: list[str] | None = None,
    min_palavras: int = 12,
) -> tuple[str, dict[str, int]]:
    """Substitui ``<!-- image -->`` pelo texto vetorial ausente da página ou remove o marcador."""
    stats = {
        "marcadores_total": 0,
        "figuras_recuperadas": 0,
        "marcadores_removidos": 0,
        "palavras_recuperadas": 0,
    }
    if _MARCADOR_IMAGEM not in md:
        return md, stats

    raw_pages = (
        list(paginas)
        if paginas is not None
        else (extrair_paginas_texto(pdf) if pdf is not None and pdf.exists() else [])
    )
    norm_pages = [_norm_chave(pg) for pg in raw_pages]

    lines = md.split("\n")
    saida: list[str] = []
    paginas_usadas: set[int] = set()
    last_page = 0

    for idx, ln in enumerate(lines):
        if _MARCADOR_IMAGEM not in ln:
            saida.append(ln)
            continue

        stats["marcadores_total"] += 1
        resto = ln.replace(_MARCADOR_IMAGEM, "").strip()

        if idx < 35 or not norm_pages:
            stats["marcadores_removidos"] += 1
            if resto:
                saida.append(resto)
            continue

        pno = _localizar_pagina(lines, idx, norm_pages, last_page)
        if pno is None or pno in paginas_usadas:
            stats["marcadores_removidos"] += 1
            if resto:
                saida.append(resto)
            continue

        last_page = pno
        md_win_norm = _norm_chave(
            " ".join(lines[max(0, idx - 35) : min(len(lines), idx + 35)])
        )
        missing_lines = _extrair_linhas_ausentes(raw_pages[pno], md_win_norm)
        n_pal = len(" ".join(missing_lines).split())
        if n_pal >= min_palavras:
            paginas_usadas.add(pno)
            stats["figuras_recuperadas"] += 1
            stats["palavras_recuperadas"] += n_pal
            if resto:
                saida.append(resto)
            saida.append("[Texto extraído da figura]")
            saida.extend(missing_lines)
        else:
            stats["marcadores_removidos"] += 1
            if resto:
                saida.append(resto)

    return "\n".join(saida), stats
