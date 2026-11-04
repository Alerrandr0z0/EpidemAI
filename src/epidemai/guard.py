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

# Unidades que tornam um número um dado epidemiológico.
UNIDADE = re.compile(
    r"\b(casos?|óbitos?|mortes?|internaç\w+|uti|%|por\s+cento|"
    r"semana\w*|se)\b", re.IGNORECASE)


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


class CitationGuard:
    """Números da resposta precisam existir no contexto recuperado."""

    def __init__(self, contexto: str):
        self.contexto = contexto or ""
        self.contexto_numeros = set(NUMERO.findall(REFERENCIA.sub(" ", self.contexto)))

    def verificar(self, resposta: str) -> GuardVerdict:
        if not resposta.strip():
            return GuardVerdict(aprovado=False, aviso="resposta vazia")
        # Só referências explícitas são eximidas; números curtos podem ser
        # doses, prazos ou percentuais e também precisam de lastro.
        numeros = NUMERO.findall(REFERENCIA.sub(" ", resposta))
        sem_lastro = [n for n in dict.fromkeys(numeros)
                      if n not in self.contexto_numeros]
        if not sem_lastro:
            return GuardVerdict(aprovado=True)
        return GuardVerdict(
            aprovado=False,
            numeros_sem_lastro=sem_lastro,
            aviso=("A resposta cita números que não aparecem no contexto "
                   "recuperado. Pode ter sido alucinação."),
        )

    def verificar_parcial(self, parcial: str) -> GuardVerdict:
        """Veredito sobre um PREFIXO da resposta.

        Para o stream (§54.1): o mesmo regex, sem custo relevante, sobre o que
        já saiu. Serve para o frontend poder marcar enquanto escreve — mas
        **não** para reprovar no meio do stream, porque o número pode ser
        "completado" nos próximos tokens (um `9` vira `9,5%`). Por isso o
        veredito definitivo é sempre o do texto inteiro, emitido no `fim`.

        A diferença para `verificar` é a tolerância: aqui um número que ainda
        não apareceu no contexto entra em `numeros_sem_lastro` sem a
        exceção dos inteiros de 1-2 dígitos, porque a checagem é
        necessariamente provisória.
        """
        if not parcial.strip():
            return GuardVerdict(aprovado=True, aviso="parcial vazio")
        numeros = NUMERO.findall(parcial)
        return GuardVerdict(
            aprovado=False,
            numeros_sem_lastro=[n for n in dict.fromkeys(numeros)
                                if n not in self.contexto_numeros],
            aviso="veredito provisório: resposta parcial",
        ) if any(n not in self.contexto_numeros for n in numeros) else \
            GuardVerdict(aprovado=True, aviso="veredito provisório: ok")
