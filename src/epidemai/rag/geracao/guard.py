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


_NUMERAIS_EXTENSO: dict[str, str] = {
    "zero": "0",
    "dois": "2",
    "duas": "2",
    "três": "3",
    "tres": "3",
    "quatro": "4",
    "cinco": "5",
    "seis": "6",
    "sete": "7",
    "oito": "8",
    "nove": "9",
    "dez": "10",
    "onze": "11",
    "doze": "12",
    "treze": "13",
    "catorze": "14",
    "quatorze": "14",
    "quinze": "15",
    "dezesseis": "16",
    "dezessete": "17",
    "dezoito": "18",
    "dezenove": "19",
    "vinte": "20",
    "trinta": "30",
    "quarenta": "40",
    "cinquenta": "50",
    "sessenta": "60",
    "setenta": "70",
    "oitenta": "80",
    "noventa": "90",
    "cem": "100",
    "cento": "100",
}
_RE_NUMERAIS_EXTENSO = re.compile(
    r"\b(" + "|".join(_NUMERAIS_EXTENSO.keys()) + r")\b",
    re.IGNORECASE,
)
_RE_CID10 = re.compile(r"\b[A-Z]\d{2}(?:\.\d{1,2})?\b")
_ENTIDADES_CLINICAS_CRITICAS = (
    "intravenosa",
    "endovenosa",
    "intramuscular",
    "subcutânea",
    "subcutanea",
    "intradérmica",
    "intradermica",
    "inalatória",
    "inalatoria",
    "oseltamivir",
    "penicilina",
    "doxiciclina",
    "rifampicina",
    "ceftriaxona",
    "ampicilina",
    "azitromicina",
    "cloroquina",
    "primaquina",
    "anfotericina",
    "ivermectina",
    "ácido acetilsalicílico",
    "acido acetilsalicilico",
    "aspirina",
)
_RE_ENTIDADE_CLINICA = re.compile(
    r"\b(" + "|".join(re.escape(e) for e in _ENTIDADES_CLINICAS_CRITICAS) + r")\b",
    re.IGNORECASE,
)


class CitationGuard:
    """Números, códigos CID-10 e entidades clínicas críticas precisam existir no contexto."""

    def __init__(self, contexto: str):
        self.contexto = contexto or ""
        ctx_sem_ref = REFERENCIA.sub(" ", self.contexto)
        brutos = NUMERO.findall(ctx_sem_ref)
        self.contexto_numeros = set(brutos) | {_canon_numero(n) for n in brutos}
        for ext in _RE_NUMERAIS_EXTENSO.findall(ctx_sem_ref):
            self.contexto_numeros.add(_NUMERAIS_EXTENSO[ext.lower()])
        self.contexto_cid10 = set(_RE_CID10.findall(ctx_sem_ref))
        self.contexto_clinico = {e.lower() for e in _RE_ENTIDADE_CLINICA.findall(ctx_sem_ref)}

    def _tem_lastro(self, n: str) -> bool:
        return n in self.contexto_numeros or _canon_numero(n) in self.contexto_numeros

    def verificar(self, resposta: str) -> GuardVerdict:
        if not resposta.strip():
            return GuardVerdict(aprovado=False, aviso="resposta vazia")
        # Só referências explícitas e marcadores ordinais de lista Markdown no início
        # de linha (ex.: "1. ", "6) ") são eximidos; números no corpo da frase
        # (doses, prazos, percentuais) continuam exigindo lastro.
        resp_sem_ref = REFERENCIA.sub(" ", resposta)
        resp_sem_ref = re.sub(r"(?m)^\s*\d+[.)]\s+", " ", resp_sem_ref)
        numeros = NUMERO.findall(resp_sem_ref)
        sem_lastro = [n for n in dict.fromkeys(numeros)
                      if not self._tem_lastro(n)]
        for ext in _RE_NUMERAIS_EXTENSO.findall(resp_sem_ref):
            dig = _NUMERAIS_EXTENSO[ext.lower()]
            if not self._tem_lastro(dig) and ext.lower() not in sem_lastro:
                sem_lastro.append(ext.lower())
        for cid in _RE_CID10.findall(resp_sem_ref):
            if cid not in self.contexto_cid10 and cid not in sem_lastro:
                sem_lastro.append(cid)
        for ent in _RE_ENTIDADE_CLINICA.findall(resp_sem_ref):
            ent_l = ent.lower()
            if ent_l not in self.contexto_clinico and ent_l not in sem_lastro:
                sem_lastro.append(ent_l)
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
        parcial_sem_ref = re.sub(r"(?m)^\s*\d+[.)]\s+", " ", REFERENCIA.sub(" ", parcial))
        numeros = NUMERO.findall(parcial_sem_ref)
        sem_lastro = [n for n in dict.fromkeys(numeros)
                      if not self._tem_lastro(n)]
        if sem_lastro:
            return GuardVerdict(
                aprovado=False,
                numeros_sem_lastro=sem_lastro,
                aviso="veredito provisório: resposta parcial",
            )
        return GuardVerdict(aprovado=True, aviso="veredito provisório: ok")
