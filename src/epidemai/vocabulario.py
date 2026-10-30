"""
KERNEL DE VOCABULÁRIO, TAXONOMIAS E CONSTANTES TERRITORIAIS
============================================================
Centraliza enums, definições de métricas, taxonomias epidemiológicas
e mapeamentos territoriais de Mossoró do contrato QuerySpec v1.0.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

CONTRATO_VERSAO = "1.0.0"
CATALOGO_VERSAO = "v0.1"


# ---------------------------------------------------------------------------
# Enums do contrato
# ---------------------------------------------------------------------------
class MetricaID(str, Enum):
    CASOS_NOTIFICADOS = "casos_notificados"
    CASOS_CONFIRMADOS = "casos_confirmados"
    OBITOS_TOTAIS = "obitos_totais"
    INTERNACOES_UTI = "internacoes_uti"
    HOSPITALIZACOES_TOTAIS = "hospitalizacoes_totais"
    SUPORTE_VENTILATORIO = "suporte_ventilatorio"
    LETALIDADE_ENCERRADOS = "letalidade_encerrados"
    LETALIDADE_NOTIFICADOS = "letalidade_notificados"
    TAXA_UTI_HOSPITALIZADOS = "taxa_uti_hospitalizados"


class DimensaoID(str, Enum):
    ANO_EPI = "ano_epi"
    SEMANA_EPI = "semana_epi"
    MES = "mes"
    ANO_NOTIFICACAO = "ano_notificacao"
    BAIRRO = "bairro"
    ZONA = "zona"
    SEXO = "sexo"
    CLASSI_FIN = "classi_fin"


# ---------------------------------------------------------------------------
# Catálogo de métricas
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DefinicaoMetrica:
    id: str
    rotulo: str
    descricao: str
    tipo: Literal["contagem", "taxa", "proporcao"]
    unidade: str
    fonte_definicao: str
    rotulo_numerador: str
    rotulo_denominador: str | None = None


CATALOGO_METRICAS: dict[str, DefinicaoMetrica] = {
    MetricaID.CASOS_NOTIFICADOS.value: DefinicaoMetrica(
        id=MetricaID.CASOS_NOTIFICADOS.value,
        rotulo="Casos notificados",
        descricao="Total de fichas de notificação de SRAG registradas.",
        tipo="contagem",
        unidade="casos",
        fonte_definicao="srag.api.routers_core:get_summary (notification_total)",
        rotulo_numerador="casos notificados",
    ),
    MetricaID.CASOS_CONFIRMADOS.value: DefinicaoMetrica(
        id=MetricaID.CASOS_CONFIRMADOS.value,
        rotulo="Casos confirmados",
        descricao="Casos com classificação final etiológica para Influenza ou COVID-19.",
        tipo="contagem",
        unidade="casos",
        fonte_definicao="srag.data.references:CONFIRMED_CLASSI_FIN",
        rotulo_numerador="casos confirmados",
    ),
    MetricaID.OBITOS_TOTAIS.value: DefinicaoMetrica(
        id=MetricaID.OBITOS_TOTAIS.value,
        rotulo="Óbitos por SRAG",
        descricao="Total de casos com evolução para óbito por SRAG (EVOLUCAO = 2).",
        tipo="contagem",
        unidade="obitos",
        fonte_definicao="srag.data.references:DEATH_OUTCOMES",
        rotulo_numerador="óbitos",
    ),
    MetricaID.INTERNACOES_UTI.value: DefinicaoMetrica(
        id=MetricaID.INTERNACOES_UTI.value,
        rotulo="Internações em UTI",
        descricao="Pacientes que necessitaram de internação em leito de UTI (UTI = 1).",
        tipo="contagem",
        unidade="casos",
        fonte_definicao="srag.api.routers_core:get_summary (uti_total)",
        rotulo_numerador="internações em UTI",
    ),
    MetricaID.HOSPITALIZACOES_TOTAIS.value: DefinicaoMetrica(
        id=MetricaID.HOSPITALIZACOES_TOTAIS.value,
        rotulo="Hospitalizações",
        descricao="Pacientes internados por SRAG (HOSPITAL = 1).",
        tipo="contagem",
        unidade="casos",
        fonte_definicao="srag.api.routers_core:get_summary (hospitalized)",
        rotulo_numerador="hospitalizações",
    ),
    MetricaID.SUPORTE_VENTILATORIO.value: DefinicaoMetrica(
        id=MetricaID.SUPORTE_VENTILATORIO.value,
        rotulo="Suporte ventilatório",
        descricao="Pacientes com suporte ventilatório invasivo ou não invasivo (SUPORT_VEN in {1, 2}).",
        tipo="contagem",
        unidade="casos",
        fonte_definicao="srag.data.references:VENTILACAO_CODES",
        rotulo_numerador="casos com suporte ventilatório",
    ),
    MetricaID.LETALIDADE_ENCERRADOS.value: DefinicaoMetrica(
        id=MetricaID.LETALIDADE_ENCERRADOS.value,
        rotulo="Letalidade (casos encerrados)",
        descricao="Percentual de óbitos em relação aos casos encerrados com desfecho cura ou óbito.",
        tipo="taxa",
        unidade="%",
        fonte_definicao="srag.api.routers_core:get_summary (death_rate)",
        rotulo_numerador="óbitos",
        rotulo_denominador="casos encerrados",
    ),
    MetricaID.LETALIDADE_NOTIFICADOS.value: DefinicaoMetrica(
        id=MetricaID.LETALIDADE_NOTIFICADOS.value,
        rotulo="Letalidade (total notificado)",
        descricao="Percentual de óbitos em relação ao universo total de notificações.",
        tipo="taxa",
        unidade="%",
        fonte_definicao="epidemai.vocabulario (alternativa contextual ao painel)",
        rotulo_numerador="óbitos",
        rotulo_denominador="casos notificados",
    ),
    MetricaID.TAXA_UTI_HOSPITALIZADOS.value: DefinicaoMetrica(
        id=MetricaID.TAXA_UTI_HOSPITALIZADOS.value,
        rotulo="Taxa de UTI entre hospitalizados",
        descricao=(
            "Proporção de internados que necessitaram de UTI. Espelha "
            "get_summary: numerador UTI=1, denominador HOSPITAL=1."
        ),
        tipo="proporcao",
        unidade="%",
        fonte_definicao="srag.api.routers_core:get_summary (uti_total / hospitalized)",
        rotulo_numerador="internações em UTI",
        rotulo_denominador="hospitalizações",
    ),
}


# ---------------------------------------------------------------------------
# Referências SIVEP (espelho de srag.data.references / loader)
# ---------------------------------------------------------------------------
DEATH_OUTCOMES = {2}
CONFIRMED_CLASSI_FIN = {1, 5}
VENTILACAO_CODES = {1, 2}
VALID_CLASSI_FIN = {1, 2, 3, 4, 5}

NOMES_CLASSI_FIN: dict[int, str] = {
    1: "Influenza",
    2: "Outros Vírus",
    3: "Outro Agente",
    4: "Não Especificada",
    5: "COVID-19",
}

OFFICIAL_BAIRROS = frozenset(
    {
        "ABOLICOES",
        "AEROPORTO",
        "ALAGADOS",
        "ALTO DA BELA VISTA",
        "ALTO DA CONCEICAO",
        "ALTO DE SAO MANOEL",
        "ALTO DO SUMARE",
        "BARROCAS",
        "BELO HORIZONTE",
        "BOA VISTA",
        "BOM JARDIM",
        "BOM JESUS",
        "CENTRO",
        "COSTA E SILVA",
        "DOM JAIME CAMARA",
        "DOZE ANOS",
        "GOV DIX SEPT ROSADO",
        "ILHA DE SANTA LUZIA",
        "ITAPETINGA",
        "LAGOA DO MATO",
        "MONSENHOR ALFREDO SIMONETI",
        "NOVA BETANIA",
        "PAREDOES",
        "PINTOS",
        "PLANALTO 13 DE MAIO",
        "REDENCAO",
        "RINCAO",
        "SANTO ANTONIO",
        "SANTA DELMIRA",
        "SANTA JULIA",
    }
)

SUB_BAIRRO_TO_BAIRRO_MAP = {
    "ABOLICOES": "ABOLICOES",
    "ABOLICAO": "ABOLICOES",
    "CIGANO": "ABOLICOES",
    "TRES VINTENS": "ABOLICOES",
    "SEM TERRA": "ABOLICOES",
    "POUSADA DOS TERMAS": "ABOLICOES",
    "MACARRAO": "AEROPORTO",
    "IPASA": "AEROPORTO",
    "QUIXABEIRINHA": "AEROPORTO",
    "WALFREDO GURGEL": "ALTO DE SAO MANOEL",
    "URICK GRAFF": "ALTO DE SAO MANOEL",
    "COAB": "ALTO DE SAO MANOEL",
    "CIDADE JARDIM": "ALTO DO SUMARE",
    "MONTE OLIMPO": "ALTO DO SUMARE",
    "PEREIROS": "ALTO DA CONCEICAO",
    "PANTANAL": "ALTO DA CONCEICAO",
    "MARCIO MARINHO": "ALTO DA BELA VISTA",
    "QUINTAS ALPHAVILLE": "ALTO DA BELA VISTA",
    "ALPHAVILLE": "ALTO DA BELA VISTA",
    "SANVILLE": "ALTO DA BELA VISTA",
    "FREITAS NOBRE": "BARROCAS",
    "CARNAUBAL": "BELO HORIZONTE",
    "PRESIDENTE COSTA E SILVA": "COSTA E SILVA",
    "TEIMOSOS": "COSTA E SILVA",
    "GERALDO MELO": "COSTA E SILVA",
    "MALVINAS": "DOM JAIME CAMARA",
    "NOVA VIDA": "DOM JAIME CAMARA",
    "TRAQUILIM": "DOM JAIME CAMARA",
    "JARDIM DAS PALMEIRAS": "DOM JAIME CAMARA",
    "DIX-SEPT ROSADO": "GOV DIX SEPT ROSADO",
    "GOVERNADOR DIX SEPT ROSADO": "GOV DIX SEPT ROSADO",
    "FORNO VELHO": "GOV DIX SEPT ROSADO",
    "BOM PASTOR": "GOV DIX SEPT ROSADO",
    "VERONIQUE": "GOV DIX SEPT ROSADO",
    "BOULEVARD": "GOV DIX SEPT ROSADO",
    "CIDADE OESTE": "ITAPETINGA",
    "CIDADA OESTE": "ITAPETINGA",
    "ALTO DO XEREM": "LAGOA DO MATO",
    "MONS ALFREDO SIMONETI": "MONSENHOR ALFREDO SIMONETI",
    "ALFREDO SIMONETI": "MONSENHOR ALFREDO SIMONETI",
    "AMERICO": "MONSENHOR ALFREDO SIMONETI",
    "OURO NEGRO": "NOVA BETANIA",
    "PORTAL DO SOL": "NOVA BETANIA",
    "SAO JOSE": "PAREDOES",
    "PLANALTO TREZE DE MAIO": "PLANALTO 13 DE MAIO",
    "ALAMEDA DOS CAJUEIROS": "PLANALTO 13 DE MAIO",
    "LIBERDADE": "PLANALTO 13 DE MAIO",
    "PAPOCO": "PLANALTO 13 DE MAIO",
    "INOCOOP": "PLANALTO 13 DE MAIO",
    "INTEGRACAO": "REDENCAO",
    "INDEPENDENCIA": "REDENCAO",
    "JARDINS": "REDENCAO",
    "VINGT ROSADO": "RINCAO",
    "TRINTA DE SETEMBRO": "RINCAO",
    "ALTO DA PELONHA": "RINCAO",
    "ODETE ROSADO": "RINCAO",
    "ALTO DAS BRISAS": "RINCAO",
    "PARQUE UNIVERSITARIO": "RINCAO",
    "SANTA HELENA": "SANTO ANTONIO",
    "WILSON ROSADO": "SANTO ANTONIO",
    "ESTRADA DA RAIZ": "SANTO ANTONIO",
    "SANDRA ROSADO": "SANTO ANTONIO",
    "JOSE AGRIPINO": "SANTO ANTONIO",
    "PARQUE DAS ROSAS": "SANTA DELMIRA",
    "NOVA ESPERANCA": "SANTA DELMIRA",
    "ROSILANDIA": "SANTA DELMIRA",
    "BOA ESPERANCA": "SANTA DELMIRA",
    "RESISTENCIA": "SANTA DELMIRA",
    "PROMORAR": "SANTA DELMIRA",
    "NOVA MOSSORO": "SANTA JULIA",
    "ROYALVILLE": "SANTA JULIA",
}

RURAL_AGGREGATE_LABEL = "AREA RURAL DE MOSSORO"
MISSING_BAIRRO_LABEL = "NAO INFORMADO"
BAIRRO_LABELS = OFFICIAL_BAIRROS | frozenset(SUB_BAIRRO_TO_BAIRRO_MAP.values()) | {
    RURAL_AGGREGATE_LABEL
}
RURAL_KEYWORDS = ("RURAL", "SITIO", "ASSENTAMENTO", "FAZENDA", "VILA RURAL")


# ---------------------------------------------------------------------------
# Contrato Pydantic (fail-closed) e utilitários
# ---------------------------------------------------------------------------
class ModeloFechado(BaseModel):
    model_config = ConfigDict(extra="forbid")


_ModeloFechado = ModeloFechado


def sem_acento(texto: str) -> str:
    nfd = unicodedata.normalize("NFD", texto)
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


_sem_acento = sem_acento


def canonical_bairro(valor: str) -> str:
    """Normaliza um label de bairro para a categoria canônica do painel."""
    if valor is None:
        raise ValueError("Bairro não pode ser nulo")
    bruto = " ".join(sem_acento(str(valor)).strip().upper().split())
    if not bruto:
        raise ValueError("Bairro vazio não é um label válido")
    if bruto in {"ZONA RURAL", "RURAL", RURAL_AGGREGATE_LABEL}:
        return RURAL_AGGREGATE_LABEL
    if bruto in {MISSING_BAIRRO_LABEL, "NAO INFORMADO", "IGNORADO", "SEM INFORMACAO"}:
        return MISSING_BAIRRO_LABEL
    if bruto in OFFICIAL_BAIRROS or bruto in SUB_BAIRRO_TO_BAIRRO_MAP.values():
        return bruto
    if bruto in SUB_BAIRRO_TO_BAIRRO_MAP:
        return SUB_BAIRRO_TO_BAIRRO_MAP[bruto]
    if any(palavra in bruto for palavra in RURAL_KEYWORDS):
        return RURAL_AGGREGATE_LABEL
    raise ValueError(
        f"Bairro '{valor}' não é um label canônico de Mossoró. "
        "Use um bairro oficial, sub-bairro mapeado ou 'AREA RURAL DE MOSSORO'."
    )


_canonical_bairro = canonical_bairro


def sql_lista(valores: Any) -> str:
    """Literal SQL apenas para constantes internas (nunca entrada do usuário)."""
    return ", ".join(f"'{v}'" for v in valores)


_sql_lista = sql_lista


class Escopo(ModeloFechado):
    agravo: Literal["SRAG"] = "SRAG"
    territorio: Literal["Mossoró"] = "Mossoró"
    fonte: Literal["2A", "2B"] = "2A"

    @field_validator("agravo", mode="before")
    @classmethod
    def _normaliza_agravo(cls, v: Any) -> Any:
        if isinstance(v, str):
            return sem_acento(v).strip().upper()
        return v

    @field_validator("territorio", mode="before")
    @classmethod
    def _normaliza_territorio(cls, v: Any) -> Any:
        if isinstance(v, str):
            limpo = sem_acento(v).strip().upper()
            if limpo in {"MOSSORO", "MOSSORÓ"}:
                return "Mossoró"
        return v


class Ordenacao(ModeloFechado):
    campo: str = "valor"
    direcao: Literal["asc", "desc"] = "desc"

    @field_validator("direcao", mode="before")
    @classmethod
    def _normaliza_direcao(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().lower()
        return v


__all__ = [
    "MetricaID",
    "DimensaoID",
    "DefinicaoMetrica",
    "CATALOGO_METRICAS",
    "CATALOGO_VERSAO",
    "CONTRATO_VERSAO",
    "NOMES_CLASSI_FIN",
    "CONFIRMED_CLASSI_FIN",
    "VALID_CLASSI_FIN",
    "DEATH_OUTCOMES",
    "VENTILACAO_CODES",
    "OFFICIAL_BAIRROS",
    "SUB_BAIRRO_TO_BAIRRO_MAP",
    "RURAL_AGGREGATE_LABEL",
    "MISSING_BAIRRO_LABEL",
    "BAIRRO_LABELS",
    "RURAL_KEYWORDS",
    "sql_lista",
    "_sql_lista",
    "canonical_bairro",
    "_canonical_bairro",
    "sem_acento",
    "_sem_acento",
    "ModeloFechado",
    "_ModeloFechado",
    "Escopo",
    "Ordenacao",
]
