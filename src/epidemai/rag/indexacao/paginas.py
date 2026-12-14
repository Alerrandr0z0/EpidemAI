"""
PÁGINAS E CITAÇÃO ABNT
======================
O índice não tinha página: o markdown do Docling não carrega marcador de
página e `fatiar` joga fora a origem física do trecho. Sem página não há como
citar em ABNT — e a pergunta do usuário era exatamente "ter o nome e a
pág, tipo citação ABNT".

Extrair do Docling de novo custaria 25-60 min de CPU. Não é preciso: o PDF
imprime o próprio número de página no rodapé, e `pdftotext -layout` (que já
era usado para extrair o dicionário) entrega o texto de cada página em menos
de um segundo. Casa-se o corpo de cada chunk com a página em que ele aparece
e aplica-se um offset constante entre o índice do PDF e o número impresso.

O offset foi medido, não assumido: 6 chunks espalhados pelos capítulos do
vol.3 deram +1011 todos — capitulo Leptospirose na pagina impressa 1053, que
é exatamente o que o sumário do próprio PDF declara para esse capitulo.

A ficha catalográfica (edicao, editora, ano, local) é lida do PDF em tempo de
indexacao e fica em `ficha.json`, porque ABNT sem local, editora e ano não é
citação ABNT.
"""
from __future__ import annotations

import re
import sqlite3
import subprocess
import unicodedata
from pathlib import Path

from epidemai.rag.contrato_indice import (
    FICHAS as FICHAS,
    _CONDICAO_POR_CAPITULO as _CONDICAO_POR_CAPITULO,
    montar_contexto as montar_contexto,
)


NUM_IMPRESSO = re.compile(r"^\s*(\d{2,4})\s*$")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s or "")
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def paginas_do_pdf(pdf: Path) -> tuple[list[str], dict[int, int]]:
    """Devolve (texto normalizado por página, índice_da_página -> número impresso)."""
    bruto = subprocess.run(["pdftotext", "-layout", str(pdf), "-"],
                           capture_output=True).stdout.decode("utf-8", "replace")
    paginas = bruto.split("\f")
    normalizados = [norm(p) for p in paginas]

    impressas: dict[int, int] = {}
    for i, p in enumerate(paginas, 1):
        linhas = [l.strip() for l in p.split("\n") if l.strip()]
        bordas = linhas[-3:] + linhas[:3] if len(linhas) > 6 else linhas
        for l in (*bordas, *linhas):
            m = NUM_IMPRESSO.match(l)
            if m:
                impressas[i] = int(m.group(1))
                break
    return normalizados, impressas


def paginar(db: sqlite3.Connection, fontes: dict[str, tuple[Path, Path]]) -> dict[str, int]:
    """Preenche a coluna `pagina` de cada chunk.

    `fontes` mapeia nome -> (pdf, markdown). Os dois caminhos vêm explícitos
    porque `nome` é truncado em 40 caracteres para caber no índice, e o
    markdown do cache usa o nome inteiro — reconstruir um a partir do outro
    dá FileNotFoundError.
    """
    resumo: dict[str, int] = {}
    for nome, (pdf, md) in fontes.items():
        if not pdf.exists() or not md.exists():
            resumo[nome] = -1
            continue
        paginas_texto, impressas = paginas_do_pdf(pdf)

        # âncora: o sumário declara a página impressa de cada capítulo.
        # Só entram âncoras cujo nome aparece UMA vez no PDF — assim a
        # própria página do sumário é descartada e sobra o corpo do capítulo.
        tabela: dict[str, int] = {}
        if md.exists():
            for nome_item, pag_item in _itens_sumario(md.read_text(encoding="utf-8")):
                tabela.setdefault(nome_item, pag_item)

        offset = _offset_direto(impressas, tabela, paginas_texto)
        if offset is None:
            resumo[nome] = -1
            continue

        n = 0
        for cid, corpo in db.execute(
                "SELECT id, corpo FROM chunks WHERE guide=?", (nome,)):
            corpo_n = norm(corpo)
            if not corpo_n:
                continue
            ancoras = [corpo_n[:100]]
            if len(corpo_n) >= 140:
                ancoras.append(corpo_n[40:140])
                ancoras.append(corpo_n[-120:-20])
            idx = next(
                (i for anc in ancoras for i, txt in enumerate(paginas_texto, 1) if anc in txt),
                None,
            )
            if idx is None:
                continue
            db.execute("UPDATE chunks SET pagina=? WHERE id=?",
                       (impressas.get(idx, idx + offset), cid))
            n += 1
        db.commit()
        resumo[nome] = n
    return resumo


_RE_TOC_PONTOS = re.compile(
    r"^\|\s*(\d+(?:\.\d+)*\s+[A-ZÀ-Ú][^|.]{4,120}?)\.{3,}\s*(\d{1,4})?\s*\|\s*(\d{1,4})?"
)


def _itens_sumario(md: str):
    """(nome, página impressa) de cada item de sumário, do markdown."""
    from .hierarquia import CELULA_TOC, CONTROLE, CAPITULO
    dentro = False
    for ln in md.split("\n"):
        limpa = CONTROLE.sub("", ln).strip()
        m_pts = _RE_TOC_PONTOS.match(limpa)
        if m_pts:
            pag_str = m_pts.group(2) or m_pts.group(3)
            if pag_str:
                yield (m_pts.group(1).strip(), int(pag_str))
            continue
        m = CELULA_TOC.match(limpa)
        if not m:
            continue
        celula, pag = m.group(1).strip(), int(m.group(2))
        if CAPITULO.match(celula):
            dentro = True
            continue
        if dentro:
            yield (celula, pag)


def _offset_direto(
    impressas: dict[int, int],
    tabela: dict[str, int],
    paginas_texto: list[str],
) -> int | None:
    """Vota o offset (impresso - índice) usando âncoras do sumário."""
    votos_sumario: dict[int, int] = {}
    votos_rodape: dict[int, int] = {}
    for nome, impresso in tabela.items():
        alvo = norm(nome)
        if len(alvo) < 10:
            continue
        for i, txt in enumerate(paginas_texto, 1):
            if txt.count(alvo) != 1:      # corpo do capítulo, não o sumário
                continue
            off_sum = impresso - i
            votos_sumario[off_sum] = votos_sumario.get(off_sum, 0) + 1
            if i in impressas:
                off_rod = impressas[i] - i
                votos_rodape[off_rod] = votos_rodape.get(off_rod, 0) + 1
            break
    votos = votos_sumario or votos_rodape
    if not votos:
        return None
    return max(votos.items(), key=lambda kv: kv[1])[0]