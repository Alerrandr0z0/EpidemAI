"""
CITATION GUARD
==============
Defesa do §7.1: o LLM nunca deve produzir um número que não veio de uma
fonte. A checagem é por regex do texto final contra o contexto recuperado.

Por que regex e não LLM-judge: o paper arXiv 2607.01852 mediu 44% de falha
na métrica de faithfulness do RAGAs em hardware modesto. Um verificador
baseado em modelo seria tão frágil quanto aquilo que deveria proteger.

Limite honesto: regex pega número solto sem lastro. Não pega alucinação
qualitativa ("a mortalidade é alta"). Para isso, o selo epistêmico no
frontend é a segunda camada, não o guard.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Números com separador de milhar ou decimal, ou inteiros soltos.
NUMERO = re.compile(
    r"(?:(?<!\d)[+\-−]|(?<![\w+\-−])|(?<=\d-)|(?<=\d−))(?:\d+/\d+|\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+[.,]\d+|"
    r"\d+[¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞]?|[¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞])(?!\d)"
)
REFERENCIA = re.compile(r"\[\s*Fonte\s+\d+\s*\]", re.IGNORECASE)


@dataclass
class GuardVerdict:
    aprovado: bool
    numeros_sem_lastro: list[str] = field(default_factory=list)
    aviso: str = ""

    def como_dict(self) -> dict:
        return {
            "aprovado": self.aprovado,
            "numeros_sem_lastro": self.numeros_sem_lastro,
            "aviso": self.aviso,
        }


def _canon_numero(n: str) -> str:
    """Canonicaliza separador de milhar e decimal ('1.234,5' -> '1234.5', '1.234' -> '1234')."""
    s = n.strip()
    if re.fullmatch(r"[+\-−]?\d{1,3}(?:\.\d{3})+(?:,\d+)?", s):
        s = s.replace(".", "").replace(",", ".")
    elif "," in s and "." not in s:
        s = s.replace(",", ".")
    return s


class CitationGuard:
    """Números da resposta precisam existir no contexto recuperado."""

    def __init__(self, contexto: str):
        self.contexto = contexto or ""
        brutos = NUMERO.findall(REFERENCIA.sub(" ", self.contexto))
        self.contexto_numeros = set(brutos) | {_canon_numero(n) for n in brutos}

    def _tem_lastro(self, n: str) -> bool:
        return n in self.contexto_numeros or _canon_numero(n) in self.contexto_numeros

    def verificar(self, resposta: str) -> GuardVerdict:
        if not resposta.strip():
            return GuardVerdict(aprovado=False, aviso="resposta vazia")
        # Só referências explícitas são eximidas; números curtos podem ser
        # doses, prazos ou percentuais e também precisam de lastro.
        numeros = NUMERO.findall(REFERENCIA.sub(" ", resposta))
        sem_lastro = [n for n in dict.fromkeys(numeros)
                      if not self._tem_lastro(n)]
        if not sem_lastro:
            return GuardVerdict(aprovado=True)
        return GuardVerdict(
            aprovado=False,
            numeros_sem_lastro=sem_lastro,
            aviso=("A resposta cita números que não aparecem no contexto "
                   "recuperado. Pode ter sido alucinação."),
        )

    def verificar_parcial(self, parcial: str) -> GuardVerdict:
        """Veredito sobre um PREFIXO da resposta durante streaming."""
        if not parcial.strip():
            return GuardVerdict(aprovado=True, aviso="parcial vazio")
        numeros = NUMERO.findall(REFERENCIA.sub(" ", parcial))
        sem_lastro = [n for n in dict.fromkeys(numeros)
                      if not self._tem_lastro(n)]
        if sem_lastro:
            return GuardVerdict(
                aprovado=False,
                numeros_sem_lastro=sem_lastro,
                aviso="veredito provisório: resposta parcial",
            )
        return GuardVerdict(aprovado=True, aviso="veredito provisório: ok")
