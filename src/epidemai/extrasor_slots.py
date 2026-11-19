"""
Extrator de slots fechados e normalização textual para o agente analítico.
"""
from __future__ import annotations

import datetime as dt
import re
import unicodedata

from .campos_ativos import Filtros, Periodo
from .vocabulario import (
    OFFICIAL_BAIRROS,
    SUB_BAIRRO_TO_BAIRRO_MAP,
    DimensaoID,
    Ordenacao,
)

__all__ = [
    "MESES_MAP",
    "extrair_slots_fechados",
    "normalizar_texto",
]


def normalizar_texto(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s or "")
    sem_pont = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return " ".join(re.sub(r"[^\w\s]", " ", sem_pont).lower().split())


MESES_MAP: dict[str, str] = {
    "janeiro": "01",
    "fevereiro": "02",
    "marco": "03",
    "abril": "04",
    "maio": "05",
    "junho": "06",
    "julho": "07",
    "agosto": "08",
    "setembro": "09",
    "outubro": "10",
    "novembro": "11",
    "dezembro": "12",
}


def _extrair_bairro_e_sexo(t: str, filtros: Filtros) -> None:
    todos_bairros = sorted(
        list(OFFICIAL_BAIRROS) + list(SUB_BAIRRO_TO_BAIRRO_MAP.keys()),
        key=len,
        reverse=True,
    )
    for b in todos_bairros:
        b_norm = normalizar_texto(b)
        if re.search(r"\b" + re.escape(b_norm) + r"\b", t):
            filtros.bairros = [SUB_BAIRRO_TO_BAIRRO_MAP.get(b, b)]
            break

    if re.search(r"\b(homem|homens|masculin[oa]s?|sexo masculino|garotos?|meninos?)\b", t):
        filtros.sexo = "M"
    elif re.search(r"\b(mulher|mulheres|feminin[oa]s?|sexo feminino|garotas?|meninas?)\b", t):
        filtros.sexo = "F"


def _extrair_idade_e_faixa(t: str, filtros: Filtros) -> None:
    # Pares numéricos só viram idade quando há âncora demográfica explícita
    # ("faixa/idade", "anos" ou sujeito como mulheres/pessoas). Isso evita que
    # percentuais, contagens, datas e durações sejam interpretados como coorte.
    m_idade_intervalo = re.search(
        r"(?:\b(?:faixa(?:\s+etaria)?|idade)\s+(?:de\s+|dos?\s+)?(\d{1,3})\s*(?:a|ate|e|\s+|aos?)\s*(\d{1,3})\b"
        r"|\b(?:entre|de)\s+(\d{1,3})\s*(?:a|ate|e|\s+|aos?)\s*(\d{1,3})"
        r"\s+(?:anos?|pessoas?|mulheres?|homens?|criancas?|adolescentes?|idos[oa]s?|adultos?|jovens?|bebes?|lactentes?)\b"
        r"|\b(\d{1,3})\s*(?:a|\s+)\s*(\d{1,3})\s+anos?\b)",
        t,
    )
    intervalo_invalido = False
    if m_idade_intervalo:
        pares = [int(g) for g in m_idade_intervalo.groups() if g is not None]
        if len(pares) == 2 and 0 <= pares[0] <= 120 and 0 <= pares[1] <= 120 and pares[0] <= pares[1]:
            filtros.idade_min, filtros.idade_max = pares[0], pares[1]
        else:
            # Havia intenção explícita de faixa etária; não cair no extrator de
            # idade única (ex.: "entre 0 e 130 anos" não vira 130 anos).
            intervalo_invalido = True

    if filtros.idade_min is None and not intervalo_invalido:
        m_idade_especifica = re.search(
            r"\b(?:com|de|idade(?: de)?)\s+(\d{1,3})\s+anos?\b|\b(\d{1,3})\s+anos(?:\s+de\s+idade)?\b",
            t,
        )
        if m_idade_especifica:
            filtros.idade_anos = int(m_idade_especifica.group(1) or m_idade_especifica.group(2))

    if re.search(r"\b(menor(?:es)? de 2 anos?|criancas pequenas|bebes|lactentes)\b", t):
        filtros.faixa_etaria = "menor_2"
    elif re.search(r"\b(idos[oa]s?|terceira idade|60 anos ou mais|60\+ anos|acima de 60 anos)\b", t):
        filtros.faixa_etaria = "idoso_60_mais"


def _extrair_tempo_e_etiologia(t: str, filtros: Filtros, dimensoes: list[DimensaoID]) -> None:
    anos = [int(a) for a in re.findall(r"\b(202[0-6])\b", t)]
    if anos:
        filtros.anos_epi = anos
    for mes_nome in MESES_MAP:
        if re.search(r"\b" + re.escape(mes_nome) + r"\b", t):
            if "por mes" in t or "cada mes" in t:
                dimensoes.append(DimensaoID.MES)
            break
    if "primeiro semestre" in t or "1 semestre" in t or "1o semestre" in t:
        ano_ref = anos[0] if anos else 2021
        filtros.anos_epi = []
        filtros.periodo = Periodo(de=dt.date(ano_ref, 1, 1), ate=dt.date(ano_ref, 6, 30), base="sintomas")

    if re.search(r"\b(covid|covid-19|sars-cov-2|coronavirus)\b", t):
        filtros.classi_fin = [5]
    elif re.search(r"(?<!sivep\s)(?<!sivep-)\b(influenza|gripe|h1n1|h3n2|flurona)\b", t):
        filtros.classi_fin = [1]


_REGRAS_DIMENSAO_TERRITORIAL = (
    ("por bairro", "nos bairros", "bairros com mais", "ranking de bairros", "top 5 bairros", "quais sao os 5 bairros"),
    ("distribuicao anual", "serie anual", "serie historica", "por ano", "a cada ano", "ao longo dos anos"),
)


def _extrair_dimensoes_temporais_ou_demograficas(t: str, dimensoes: list[DimensaoID]) -> tuple[Ordenacao | None, int | None] | None:
    if "pico" in t or "ano com mais casos" in t or "maior pico" in t:
        dimensoes.append(DimensaoID.ANO_EPI)
        return Ordenacao(campo="valor", direcao="desc"), 1
    if "por sexo" in t or "distribuicao por sexo" in t or "por genero" in t:
        dimensoes.append(DimensaoID.SEXO)
        return Ordenacao(campo="valor", direcao="desc"), None
    if "zona" in t or ("urbana" in t and "rural" in t):
        dimensoes.append(DimensaoID.ZONA)
        return Ordenacao(campo="valor", direcao="desc"), None
    if "mes" in t and ("mais casos" in t or "pico" in t or "sazonal" in t):
        dimensoes.append(DimensaoID.MES)
        return Ordenacao(campo="valor", direcao="desc"), 1
    if re.search(r"\b(agentes?\s+etiologic[oa]s?|etiologia|classificacao\s+final|principal\s+agente)\b", t):
        dimensoes.append(DimensaoID.CLASSI_FIN)
        lim = 1 if re.search(r"\b(principal|predominante|mais\s+comum|maior)\b", t) else None
        return Ordenacao(campo="valor", direcao="desc"), lim
    return None


def _extrair_dimensoes_slots(t: str, filtros: Filtros, dimensoes: list[DimensaoID]) -> tuple[Ordenacao | None, int | None]:
    if any(p in t for p in _REGRAS_DIMENSAO_TERRITORIAL[0]):
        dimensoes.append(DimensaoID.BAIRRO)
        m_lim = re.search(r"\b(?:top|os|as)\s*(\d+)\b", t)
        return Ordenacao(campo="valor", direcao="desc"), (int(m_lim.group(1)) if m_lim else 5)
    if any(p in t for p in _REGRAS_DIMENSAO_TERRITORIAL[1]):
        dimensoes.append(DimensaoID.ANO_EPI)
        if not filtros.anos_epi:
            filtros.anos_epi = [2021, 2022, 2023, 2024, 2025]
        return Ordenacao(campo="ano_epi", direcao="asc"), None
    achado = _extrair_dimensoes_temporais_ou_demograficas(t, dimensoes)
    return achado if achado is not None else (None, None)


def extrair_slots_fechados(
    texto: str,
) -> tuple[Filtros, list[DimensaoID], Ordenacao | None, int | None]:
    """Extrai determinísticamente slots demográficos, territoriais e temporais fechados."""
    t = normalizar_texto(texto)
    filtros = Filtros()
    dimensoes: list[DimensaoID] = []
    _extrair_bairro_e_sexo(t, filtros)
    _extrair_idade_e_faixa(t, filtros)
    _extrair_tempo_e_etiologia(t, filtros, dimensoes)
    ordenacao, limite = _extrair_dimensoes_slots(t, filtros, dimensoes)
    return filtros, dimensoes, ordenacao, limite
