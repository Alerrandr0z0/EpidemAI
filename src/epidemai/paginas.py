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

# Fichas catalográficas confirmadas lendo os PDFs (6ª edição revisada /
# Brasília DF 2024 / Editora MS nos volumes; 1ª edição eletrônica no guia da
# Covid). Ficam aqui porque são quatro valores fixos e reextraí-los a cada
# indexação seria ler 4 PDFs por nada.
FICHAS: dict[str, dict] = {
    "Guia de vigilância em saúde - vol. 1": {
        "titulo": "Guia de vigilância em saúde",
        "edicao": "6. ed. rev.",
        "ano": "2024",
        "local": "Brasília, DF",
        "editora": "Editora MS",
        "volumes": ["v. 1"],
    },
    "Guia de vigilância em saúde - vol. 2": {
        "titulo": "Guia de vigilância em saúde",
        "edicao": "6. ed. rev.",
        "ano": "2024",
        "local": "Brasília, DF",
        "editora": "Editora MS",
        "volumes": ["v. 2"],
    },
    "Guia de vigilância em saúde - vol. 3": {
        "titulo": "Guia de vigilância em saúde",
        "edicao": "6. ed. rev.",
        "ano": "2024",
        "local": "Brasília, DF",
        "editora": "Editora MS",
        "volumes": ["v. 3"],
    },
    "Guia - Vigilância integrada da Covid-19,": {
        "titulo": "Guia de vigilância integrada da COVID-19, influenza e outros "
                  "vírus respiratórios de importância em saúde pública",
        "edicao": "1. ed. eletr.",
        "ano": "2024",
        "local": "Brasília, DF",
        "editora": "Editora MS",
        "volumes": [],
    },
}

# Condição clínica por capítulo, para o cabeçalho de escopo (Fase 1).
# Só as capítulos respiratórios cobertos pelo guia integrado entram aqui;
# para os demais, o campo `Tipo` é omitido — não se inventa taxonomia.
_CONDICAO_POR_CAPITULO = {
    "INFLUENZA SAZONAL": "SRAG",
    "Influenza sazonal": "SRAG",
    "COVID-19": "SRAG",
}


def montar_contexto(nomemd: str, trilha: list[str],
                    fichas: dict[str, dict] | None = None) -> str:
    """Cabeçalho canônico de escopo do chunk (Contextual Chunking).

    Substitui o breadcrumb antigo (`"{stem}. {' > '.join(trilha)}."`), que
    levava o nome do arquivo truncado a 40 chars. O guia real vem de
    `ficha.json` (FICHAS); `fichas` é injetável para o teste não depender do
    conteúdo do ficha. Campos omitidos não deixam `|` pendente.
    """
    fichas = FICHAS if fichas is None else fichas
    guia = (fichas.get(nomemd) or {}).get("titulo") or nomemd
    partes = [f"Guia: {guia}"]
    if len(trilha) >= 2:
        partes.append(f"Agravo: {trilha[0]}")
        tipo = _CONDICAO_POR_CAPITULO.get(trilha[0])
        if tipo:
            partes.append(f"Tipo: {tipo}")
        partes.append(f"Seção: {trilha[1]}")
    else:
        partes.append(f"Seção: {trilha[0]}")
    return "[Contexto Clínico: " + " | ".join(partes) + "]"


NUM_IMPRESSO = re.compile(r"^\s*(\d{2,4})\s*$")
_cache_paginas: list[str] = []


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
        for l in linhas:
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
    global _cache_paginas  # noqa: PLW0603
    resumo: dict[str, int] = {}
    for nome, (pdf, md) in fontes.items():
        if not pdf.exists() or not md.exists():
            resumo[nome] = -1
            continue
        _cache_paginas, impressas = paginas_do_pdf(pdf)
        if not impressas:
            resumo[nome] = -1
            continue

        # âncora: o sumário declara a página impressa de cada capítulo.
        # Só entram âncoras cujo nome aparece UMA vez no PDF — assim a
        # própria página do sumário é descartada e sobra o corpo do capítulo.
        tabela: dict[str, int] = {}
        if md.exists():
            for nome_item, pag_item in _itens_sumario(md.read_text(encoding="utf-8")):
                tabela.setdefault(nome_item, pag_item)

        offset = _offset_direto(impressas, tabela)
        if offset is None:
            resumo[nome] = -1
            continue

        n = 0
        for cid, corpo in db.execute(
                "SELECT id, corpo FROM chunks WHERE guide=?", (nome,)):
            s = norm(corpo)[:120]
            if not s:
                continue
            idx = next((i for i, txt in enumerate(_cache_paginas, 1) if s in txt), None)
            if idx is None:
                continue
            db.execute("UPDATE chunks SET pagina=? WHERE id=?",
                       (impressas.get(idx, idx + offset), cid))
            n += 1
        db.commit()
        resumo[nome] = n
    return resumo


def _itens_sumario(md: str):
    """(nome, página impressa) de cada item de sumário, do markdown."""
    from .hierarquia import CELULA_TOC, CONTROLE, CAPITULO
    dentro = False
    for ln in md.split("\n"):
        m = CELULA_TOC.match(CONTROLE.sub("", ln).strip())
        if not m:
            continue
        celula, pag = m.group(1).strip(), int(m.group(2))
        if CAPITULO.match(celula):
            dentro = True
            continue
        if dentro:
            yield (celula, pag)


def _offset_direto(impressas: dict[int, int], tabela: dict[str, int]) -> int | None:
    """Vota o offset (impresso - índice) usando âncoras do sumário."""
    votos: dict[int, int] = {}
    paginas_texto = _cache_paginas
    for nome, impresso in tabela.items():
        alvo = norm(nome)
        if len(alvo) < 10:
            continue
        for i, txt in enumerate(paginas_texto, 1):
            if txt.count(alvo) != 1:      # corpo do capítulo, não o sumário
                continue
            if i in impressas:
                off = impressas[i] - i
                votos[off] = votos.get(off, 0) + 1
                break
    if not votos:
        return None
    return max(votos.items(), key=lambda kv: kv[1])[0]