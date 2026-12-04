"""
HIERARQUIA DE CAPÍTULOS — reconstrução a partir do sumário
=========================================================
O defeito nº 3 do índice, e por que este módulo existe:

O Docling achata a hierarquia do PDF. Medido nos 4 guias: **3576 headings,
todos em `##`, zero em `#`**. E o modelo interno do Docling também não salva:
abrir as páginas 25-48 do vol.3 devolve 75 `section_header`, todos com
`level=1`. A informação não sobrevive ao parser.

Consequência medida: o `contexto` de cada chunk ficou sendo
    "Guia de vigilância em saúde - vol. 3. GUIA DE VIGILÂNCIA EM SAÚDE > }FASE TARDIA."
ou seja, **2164 de 2164 chunks (100%) com hierarquia de 1 nível**. O
Contextual Retrieval que o plano dá como implementado estava inoperante: o
prefixo repetia o título e não distinguia "FASE TARDIA da leptospirose" de
"FASE TARDIA" de outra doença.

A reparação não é adivinhação: o sumário de cada PDF lista os capítulos na
ordem do documento, com página. É dado explícito. O algoritmo percorre os
headings do corpo mantendo o capítulo "aberto" pelo sumário; o capítulo vira
o primeiro nível da trilha e o heading, o segundo.

Guia da Covid é caso aparte: o sumário traz só o nível 1 ("1 VIGILÂNCIA
INTEGRADA...") e a numeração completa vive no próprio título
("3.5.4 SÍNDROME RESPIRATÓRIA AGUDA GRAVE"). Ali o primeiro inteiro do
título casa com o número do capítulo do sumário.
"""
from __future__ import annotations

import re
import unicodedata

CELULA_TOC = re.compile(r"^\|\s*([^|]{3,110}?)\s*\|\s*(\d{1,4})\s*\|\s*$")
# O Docling deixa caracteres de controle (\x08 = backspace) dentro das
# células das tabelas do vol.2. Sem esta limpeza, 'CAPÍTULO 4\x08' não casa
# com CAPITULO e o volume inteiro fica sem capítulo.
CONTROLE = re.compile(r"[\x00-\x1f\x7f]")
# Sumário com "dot leaders" em vez de coluna de página separada — é o
# formato do guia da Covid: "| 1 VIGILÂNCIA INTEGRADA... | 11"
CELULA_PONTOS = re.compile(r"^\|\s*(\d{1,2})\s+([A-ZÀ-Ú][^|.]{4,120}?)\.{3,}")
CAPITULO = re.compile(r"^cap[íi]tulo\s+\d+$", re.I)
# linha de sumário numerada: "1 VIGILÂNCIA INTEGRADA DA COVID-19..."
TOC_NUMERADO = re.compile(r"^(\d{1,2})\s+([A-ZÀ-Ú].{4,})$")
# seção numerada no corpo: "3.5.4 SÍNDROME RESPIRATÓRIA AGUDA GRAVE (SRAG)"
SECAO_NUMERADA = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\s+(\S.*)$")
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.M)


def norm(s: str) -> str:
    """Minúsculas, sem acento, só alfanumérico — para comparar dois títulos."""
    s = unicodedata.normalize("NFD", s or "")
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def celulas(md: str):
    """Todos os pares (nome, pagina) de linha de tabela, nos dois formatos.

    Formato A — coluna de página própria:  "| CAPÍTULO 10      |  1017 |"
    Formato B — dot leaders:               "| 1 VIGILÂNCIA...  |  11    |"
    """
    for ln in md.split("\n"):
        ln = CONTROLE.sub("", ln).strip()
        m = CELULA_TOC.match(ln)
        if m:
            yield m.group(1).strip(), m.group(2)
            continue
        m = CELULA_PONTOS.match(ln)
        if m:
            yield f"{m.group(1)} {m.group(2).strip()}", m.group(1)


def sumario(md: str) -> tuple[list[str], dict[str, str]]:
    """Devolve (capítulos nomeados na ordem, capítulos numerados por número).

    "Nomeados" são os itens que seguem um "CAPÍTULO N" (volumes 1-3).
    "Numerados" são as linhas "N TÍTULO" do guia da Covid.
    """
    nomeados: list[str] = []
    numerados: dict[str, str] = {}
    dentro_de_capitulo = False

    for celula, _pag in celulas(md):
        if not celula or re.fullmatch(r"[.\s|]*", celula):
            continue

        if CAPITULO.match(celula):
            dentro_de_capitulo = True
            continue
        num = TOC_NUMERADO.match(celula)
        if num:
            numerados.setdefault(num.group(1), num.group(2).strip())
            dentro_de_capitulo = False
            continue
        if dentro_de_capitulo and norm(celula) not in NAO_E_CAPITULO:
            nomeados.append(celula)

    return nomeados, numerados


FIM_DE_CAPITULO = {"referencias", "referencias bibliograficas", "referencias bibliografica"}
# Itens de sumário que não são capítulo. "EQUIPE DE COLABORADORES" aparece
# como item nos volumes 1 e 3 (é a folha de créditos da equipe editorial, que
# o PDF lista na mesma tabela) e viraria um capítulo fantasma no fim.
NAO_E_CAPITULO = {
    "equipe de colaboradores", "apresentacao", "sumario", "prefacio",
    "ficha catalografica", "ficha tecnica", "edicao cientifica",
    "pontos focais", "colaboracao", "errata", "indice",
}


def rastrear(md: str) -> list[tuple[str, str]]:
    """Para cada heading do corpo, na ordem, devolve (capitulo, secao).

    Duas âncoras, porque nenhuma basta sozinha:

    1. NOME — o heading casa com um capítulo do sumário. Resolve o vol.1
       (25/27) e o guia da Covid (6/6).

    2. FIM DE CAPÍTULO — nos guias do MS cada capítulo termina numa seção
       "REFERÊNCIAS". O vol.3 tem exatamente 20 REFERÊNCIAS para 20 capítulos
       no sumário. E é a única âncora que funciona ali, porque o Docling
       NÃO emite heading para o título do capítulo nesse guia: entre
       "HANTAVIROSE" e "CARACTERÍSTICAS GERAIS" da leptospirose não existe
       nenhum "LEPTOSPIROSE" no corpo. Sem esta âncora, 613 headings do
       vol.3 ficariam todos atribuídos a "Hantavirose" — e o erro é
       silencioso, porque o campo continua preenchido.

    O capítulo só avança, nunca retrocede: é o que impede que um nome
    repetido ("INTRODUÇÃO", que abre quase todo capítulo) reabra o errado.

    A busca por nome salta até JANELA posições porque o sumário às vezes
    embrulha um capítulo em duas linhas e ele nunca casa exato com nenhum
    heading. Sem o salto o ponteiro travava e o documento inteiro ia para o
    capítulo anterior.
    """
    JANELA = 3
    nomeados, numerados = sumario(md)
    alvos = [norm(n) for n in nomeados]
    posicao = {a: i for i, a in enumerate(alvos)}
    ponteiro = 0
    capitulo = ""
    fechou = False
    saida: list[tuple[str, str]] = []

    for titulo in HEADING.findall(md):
        titulo = titulo.strip()
        nt = norm(titulo)
        if not nt:
            continue

        # guia da Covid: o primeiro inteiro do título diz o capítulo
        sec = SECAO_NUMERADA.match(titulo)
        if sec:
            num = numerados.get(sec.group(1).split(".")[0])
            if num and num != capitulo:
                capitulo = num

        abriu = False
        p = posicao.get(nt)
        if p is not None and ponteiro <= p <= ponteiro + JANELA:
            capitulo, ponteiro, abriu = nomeados[p], p + 1, True
        elif fechou and ponteiro < len(nomeados):
            capitulo, ponteiro, abriu = nomeados[ponteiro], ponteiro + 1, True

        if not abriu:
            fechou = nt in FIM_DE_CAPITULO
        else:
            # um capítulo que abre no nome não pode ser o REFERÊNCIAS final
            fechou = nt in FIM_DE_CAPITULO and nt not in alvos

        saida.append((capitulo, titulo))

    return saida