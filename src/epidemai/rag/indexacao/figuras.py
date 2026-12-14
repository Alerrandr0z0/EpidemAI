"""Recuperação de texto vetorial nativo em figuras/fluxogramas perdidos pelo Docling."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata

log = logging.getLogger(__name__)
_OCR_MOTOR = None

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


def _paginas_com_raster(pdf: Path, min_dim: int = 200) -> set[int]:
    """Retorna índices 0-based de páginas com imagens raster >= min_dim x min_dim."""
    try:
        proc = subprocess.run(
            ["pdfimages", "-list", str(pdf)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return set()
    if proc.returncode != 0:
        return set()
    paginas: set[int] = set()
    for ln in proc.stdout.splitlines()[2:]:
        parts = ln.split()
        if len(parts) >= 5 and parts[2] == "image":
            try:
                pg, w, h = int(parts[0]), int(parts[3]), int(parts[4])
            except ValueError:
                continue
            if w >= min_dim and h >= min_dim and pg >= 1:
                paginas.add(pg - 1)
    return paginas


def _obter_ocr_motor():
    global _OCR_MOTOR
    if _OCR_MOTOR is None:
        from rapidocr import RapidOCR
        _OCR_MOTOR = RapidOCR()
    return _OCR_MOTOR


def _ocr_pagina_pdf(
    pdf: Path,
    page_idx: int,
    *,
    min_conf: float = 0.72,
    cache_path: Path | None = None,
) -> list[str]:
    """Extrai linhas via OCR (pdftoppm + RapidOCR) de uma página raster do PDF."""
    cache: dict[str, list[str]] = {}
    chave = ""
    if cache_path is not None:
        try:
            chave = f"{pdf.name}:{pdf.stat().st_size}:{page_idx}"
            if cache_path.is_file():
                cache = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cache.get(chave), list):
                    return list(cache[chave])
        except (OSError, ValueError, TypeError):
            cache = {}

    pg_num = page_idx + 1
    linhas_ok: list[str] = []
    try:
        motor = _obter_ocr_motor()
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "pg"
            proc = subprocess.run(
                ["pdftoppm", "-png", "-r", "150", "-f", str(pg_num), "-l", str(pg_num), str(pdf), str(prefix)],
                capture_output=True,
                timeout=60,
                check=False,
            )
            if proc.returncode != 0:
                log.warning("pdftoppm falhou na página %d de %s", pg_num, pdf.name)
                return []
            imgs = sorted(Path(tmp).glob("pg-*.png"))
            if not imgs:
                return []
            res = motor(str(imgs[0]))
            txts = list(getattr(res, "txts", None) or [])
            scores = list(getattr(res, "scores", None) or [])
            for i, txt in enumerate(txts):
                sc = float(scores[i]) if i < len(scores) else 1.0
                if sc >= min_conf and str(txt).strip():
                    linhas_ok.append(str(txt).strip())
    except (ImportError, FileNotFoundError, subprocess.SubprocessError, OSError, RuntimeError) as exc:
        log.warning("OCR indisponível/falhou em %s p.%d: %s", pdf.name, pg_num, exc)
        return []

    if cache_path is not None and chave:
        try:
            cache[chave] = linhas_ok
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass
    return linhas_ok


def _tem_ancora_figura(lines: list[str], idx: int, missing_lines: list[str]) -> bool:
    viz = " ".join(lines[max(0, idx - 3) : min(len(lines), idx + 4)])
    if re.search(r"\bfigura\b", viz, re.IGNORECASE):
        return True
    return any("cid-10" in ln.lower() for ln in missing_lines)


def recuperar_texto_figuras(
    md: str,
    pdf: Path | None = None,
    *,
    paginas: list[str] | None = None,
    min_palavras: int = 12,
    min_palavras_figura: int = 4,
    usar_ocr: bool = True,
    ocr_cache: Path | None = None,
) -> tuple[str, dict[str, int]]:
    """Substitui ``<!-- image -->`` pelo texto vetorial ausente da página ou via OCR raster."""
    stats = {
        "marcadores_total": 0,
        "figuras_recuperadas": 0,
        "figuras_ocr": 0,
        "marcadores_removidos": 0,
        "palavras_recuperadas": 0,
        "palavras_ocr": 0,
    }
    if _MARCADOR_IMAGEM not in md:
        return md, stats

    raw_pages = (
        list(paginas)
        if paginas is not None
        else (extrair_paginas_texto(pdf) if pdf is not None and pdf.exists() else [])
    )
    norm_pages = [_norm_chave(pg) for pg in raw_pages]
    paginas_raster = (
        _paginas_com_raster(pdf)
        if usar_ocr and pdf is not None and pdf.exists()
        else set()
    )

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
        if "equipedecolaboradores" in md_win_norm or "bibliotecavirtualemsaude" in md_win_norm:
            stats["marcadores_removidos"] += 1
            if resto:
                saida.append(resto)
            continue

        missing_lines = _extrair_linhas_ausentes(raw_pages[pno], md_win_norm)
        n_pal = len(" ".join(missing_lines).split())
        limiar = min_palavras_figura if _tem_ancora_figura(lines, idx, missing_lines) else min_palavras
        if n_pal >= limiar:
            paginas_usadas.add(pno)
            stats["figuras_recuperadas"] += 1
            stats["palavras_recuperadas"] += n_pal
            if resto:
                saida.append(resto)
            saida.append("[Texto extraído da figura]")
            saida.extend(missing_lines)
        elif usar_ocr and pdf is not None and pno in paginas_raster:
            ocr_raw = _ocr_pagina_pdf(pdf, pno, cache_path=ocr_cache)
            ocr_lines = _extrair_linhas_ausentes("\n".join(ocr_raw), md_win_norm)
            n_pal_ocr = len(" ".join(ocr_lines).split())
            if n_pal_ocr >= min_palavras:
                paginas_usadas.add(pno)
                stats["figuras_recuperadas"] += 1
                stats["figuras_ocr"] += 1
                stats["palavras_recuperadas"] += n_pal_ocr
                stats["palavras_ocr"] += n_pal_ocr
                if resto:
                    saida.append(resto)
                saida.append("[Texto extraído da figura (OCR)]")
                saida.extend(ocr_lines)
            else:
                stats["marcadores_removidos"] += 1
                if resto:
                    saida.append(resto)
        else:
            stats["marcadores_removidos"] += 1
            if resto:
                saida.append(resto)

    return "\n".join(saida), stats
