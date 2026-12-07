"""
CLASSIFICAÇÃO DE RECUSA
=======================

O modelo pode responder "não encontrei" de várias formas: ``Não encontrou.``,
``O contexto fornecido não detalha...``, ``Não há informações sobre...``. Sem
uma classificação, o pipeline devolve essas respostas como ``DOCUMENTAL`` só
porque existem blocos recuperados — e o frontend mostra o selo azul e as fontes
para uma resposta que não é documental.

Aqui a decisão é conservadora: só conta como recusa o padrão que aparece no
**início** da resposta. Uma resposta que começa com conteúdo e depois diz
"não encontrei X" continua sendo uma resposta (possivelmente parcial); não é
o caso deste detector.

O detector é pós-hoc de propósito. Mudar o prompt para exigir um sentinela
mudaria todas as respostas e quebraria o gate byte-a-byte do caminho textual;
a classificação não altera um único token gerado.
"""
from __future__ import annotations

import re

from epidemai.rag.recuperacao.lexical import sem_acento

# Sem acento e minúsculo: a mesma normalização do índice. Os padrões são
# ancorados no começo e limitados aos primeiros 240 chars — o suficiente para
# a primeira frase, sem varrer uma resposta longa atrás de "não".
_PADROES = (
    re.compile(r"^nao\s+(encontrei|encontrou|foi\s+possivel\s+encontrar)\b"),
    re.compile(r"^o\s+contexto(?:\s+(?:fornecido|recuperado|disponivel|acima))?"
               r"\s+nao\b"),
    re.compile(r"^nao\s+ha\s+(informa|detalh|dados|conteudo|referencia)"),
    re.compile(r"^nao\s+(contem|detalha|aborda|menciona|fornece)\s+"
               r"(informa|detalh|conteudo|referencia|o\s+que)"),
    re.compile(r"^as\s+(informacoes|fontes)\s+(disponiveis\s+)?nao\b"),
)


_PREFIXO_MD = re.compile(r"^[\s>*_#`\-]+")
_PREAMBULO_RECUSA = re.compile(
    r"^(?:(?:desculpe|infelizmente)[,.:!\s]+|"
    r"(?:com\s+base\s+no|de\s+acordo\s+com\s+o|segundo\s+o)\s+contexto"
    r"(?:\s+(?:fornecido|recuperado|disponivel|acima))?[,:\s]+)+",
)


def eh_recusa(texto: str) -> bool:
    """True quando a resposta é uma recusa explícita no começo do texto.

    Não tenta medir "utilidade" nem detectar alucinação: é só a distinção de
    contrato entre ``DOCUMENTAL`` e ``SEM_RESPOSTA``. A decisão fica no
    pipeline, que troca a resposta pelo texto canônico de ``SEM_RESPOSTA``.
    """
    if not texto:
        return False
    alvo = _PREFIXO_MD.sub("", sem_acento(texto).lstrip())
    alvo = _PREAMBULO_RECUSA.sub("", alvo)[:240]
    return any(padrao.match(alvo) for padrao in _PADROES)
