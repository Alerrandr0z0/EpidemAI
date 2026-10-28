"""
CONTRATO E COMPILADOR DE CONSULTAS ANALÍTICAS (FATIA 2, v0.1)
=============================================================
Camada semântica determinística para consultas quantitativas sobre SRAG.
O LLM não escreve SQL nem seleciona denominadores; o LLM preenche o contrato
tipado ``Consulta``, validado por Pydantic com ``extra="forbid"`` e compilado
para SQL parametrizado.

Invariantes implementados
-------------------------
- I1/I2: o LLM não escreve SQL nem escolhe numerador/denominador.
- I3: falha fechada. Campo desconhecido, tipo errado, filtro não implementado
  ou combinação proibida levantam erro de validação; nunca devolvem 0.
- I4: todo resultado carrega proveniência (hash, datas e versão do catálogo).
- I5: o tempo canônico é epidemiológico: ``ano_epi`` derivado de ``DT_SIN_PRI``
  com a mesma convenção do painel (``epi_week_year``: semana começa no domingo
  e pertence ao ano da quarta-feira).
- I6: o território é normalizado como em ``normalize_territory_labels`` e
  agregações por bairro aplicam ``k=5``. A letalidade pontual não é suprimida
  por tamanho de denominador, apenas sinalizada.
- I7: o escopo da 2A é SRAG + Mossoró.

Fonte de verdade: ``PET-SRAG/SRAGBack`` (references.py, filters.py,
territorial.py, routers_core.py). As constantes são replicadas aqui e
verificadas por testes de paridade em ``tests/test_consulta_dados.py``.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import sqlite3
import unicodedata
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


CONTRATO_VERSAO = "0.1.0"
CATALOGO_VERSAO = "v0.1"
LIMIAR_DENOMINADOR_PEQUENO = 20
LIMIAR_K_ANONIMATO = 5
LIMIAR_DIAS_DESATUALIZADO = 90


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
        fonte_definicao="epidemai.consulta (alternativa contextual ao painel)",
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
# Contrato Pydantic (fail-closed)
# ---------------------------------------------------------------------------
class _ModeloFechado(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _sem_acento(texto: str) -> str:
    nfd = unicodedata.normalize("NFD", texto)
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


def _canonical_bairro(valor: str) -> str:
    """Normaliza um label de bairro para a categoria canônica do painel."""
    bruto = " ".join(_sem_acento(str(valor)).strip().upper().split())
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


class Escopo(_ModeloFechado):
    agravo: Literal["SRAG"] = "SRAG"
    territorio: Literal["Mossoró"] = "Mossoró"
    fonte: Literal["2A", "2B"] = "2A"

    @field_validator("agravo", mode="before")
    @classmethod
    def _normaliza_agravo(cls, v: Any) -> Any:
        if isinstance(v, str):
            return _sem_acento(v).strip().upper()
        return v

    @field_validator("territorio", mode="before")
    @classmethod
    def _normaliza_territorio(cls, v: Any) -> Any:
        if isinstance(v, str):
            limpo = _sem_acento(v).strip().upper()
            if limpo in {"MOSSORO", "MOSSORÓ"}:
                return "Mossoró"
        return v


class Periodo(_ModeloFechado):
    de: dt.date
    ate: dt.date
    base: Literal["sintomas", "notificacao"] = "sintomas"

    @model_validator(mode="after")
    def _ordem(self) -> Periodo:
        if self.de > self.ate:
            raise ValueError("periodo.de deve ser menor ou igual a periodo.ate")
        return self


class Filtros(_ModeloFechado):
    anos_epi: list[int] = Field(default_factory=list)
    periodo: Periodo | None = None
    bairros: list[str] = Field(default_factory=list)
    classi_fin: list[int] = Field(default_factory=list)
    gravidade: list[Literal["uti", "internacao", "ventilacao"]] = Field(default_factory=list)
    sexo: Literal["M", "F", "I"] | None = None
    faixa_etaria: Literal["menor_2", "idoso_60_mais"] | None = None
    idade_anos: int | None = Field(default=None, ge=0, le=130)
    idade_min: int | None = Field(default=None, ge=0, le=130)
    idade_max: int | None = Field(default=None, ge=0, le=130)

    @field_validator("anos_epi")
    @classmethod
    def _valida_anos(cls, anos: list[int]) -> list[int]:
        if len(set(anos)) != len(anos):
            raise ValueError("anos_epi não pode conter duplicatas")
        for ano in anos:
            if not 2000 <= ano <= 2100:
                raise ValueError(f"ano_epi fora do intervalo plausível: {ano}")
        return anos

    @field_validator("bairros")
    @classmethod
    def _valida_bairros(cls, bairros: list[str]) -> list[str]:
        canonicos = [_canonical_bairro(b) for b in bairros]
        if len(set(canonicos)) != len(canonicos):
            raise ValueError("bairros não pode conter duplicatas")
        return canonicos

    @field_validator("classi_fin")
    @classmethod
    def _valida_classi(cls, valores: list[int]) -> list[int]:
        if len(set(valores)) != len(valores):
            raise ValueError("classi_fin não pode conter duplicatas")
        invalidos = set(valores) - VALID_CLASSI_FIN
        if invalidos:
            raise ValueError(f"classi_fin inválido: {sorted(invalidos)}")
        return valores

    @field_validator("gravidade")
    @classmethod
    def _valida_gravidade(cls, valores: list[str]) -> list[str]:
        if len(set(valores)) != len(valores):
            raise ValueError("gravidade não pode conter duplicatas")
        return valores

    @field_validator("sexo", mode="before")
    @classmethod
    def _normaliza_sexo(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().upper()
        return v

    @model_validator(mode="after")
    def _valida_idades_cruzadas(self) -> Filtros:
        if self.idade_min is not None and self.idade_max is not None:
            if self.idade_min > self.idade_max:
                raise ValueError("idade_min deve ser menor ou igual a idade_max")
        if self.idade_anos is not None and (self.idade_min is not None or self.idade_max is not None):
            raise ValueError("Não combine idade_anos com idade_min ou idade_max")
        return self


class Ordenacao(_ModeloFechado):
    campo: str = "valor"
    direcao: Literal["asc", "desc"] = "desc"

    @field_validator("direcao", mode="before")
    @classmethod
    def _normaliza_direcao(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().lower()
        return v


class Consulta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contrato_versao: Literal["0.1.0"] = CONTRATO_VERSAO
    escopo: Escopo = Field(default_factory=Escopo)
    metrica: MetricaID
    dimensoes: list[DimensaoID] = Field(default_factory=list)
    filtros: Filtros = Field(default_factory=Filtros)
    ordenacao: Ordenacao | None = None
    limite: int | None = Field(default=None, ge=1, le=1000)

    @model_validator(mode="after")
    def _regras(self) -> Consulta:
        if len(set(self.dimensoes)) != len(self.dimensoes):
            raise ValueError("dimensoes não pode conter duplicatas")
        if self.filtros.anos_epi and self.filtros.periodo is not None:
            raise ValueError("Use filtros.anos_epi ou filtros.periodo, não ambos")
        if (
            self.metrica == MetricaID.CASOS_CONFIRMADOS
            and self.filtros.classi_fin
            and not set(self.filtros.classi_fin) <= CONFIRMED_CLASSI_FIN
        ):
            raise ValueError(
                "classi_fin contradiz casos_confirmados: use apenas {1, 5} ou omita"
            )
        if self.ordenacao is not None:
            permitidos = {"valor", "numerador", "denominador"} | {
                d.value for d in self.dimensoes
            }
            if self.ordenacao.campo not in permitidos:
                raise ValueError(
                    f"ordenacao.campo '{self.ordenacao.campo}' não está no SELECT. "
                    f"Permitidos: {sorted(permitidos)}"
                )
        return self

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Consulta:
        return cls.model_validate(data)


# Compatibilidade com importações anteriores.
FiltrosConsulta = Filtros
PeriodoFiltro = Periodo
OrdenacaoConsulta = Ordenacao


# ---------------------------------------------------------------------------
# Expressões SQL determinísticas
# ---------------------------------------------------------------------------
def _sql_lista(valores: Any) -> str:
    """Literal SQL apenas para constantes internas (nunca entrada do usuário)."""
    return ", ".join(f"'{v}'" for v in valores)


_BAIRRO_SQL = (
    "CASE "
    "WHEN TRIM(UPPER(COALESCE(BAIRRO_REF, ''))) = '' THEN 'NAO INFORMADO' "
    "WHEN TRIM(UPPER(BAIRRO_REF)) = 'ZONA RURAL' THEN 'AREA RURAL DE MOSSORO' "
    f"WHEN TRIM(UPPER(BAIRRO_REF)) IN ({_sql_lista(sorted(BAIRRO_LABELS))}) "
    "THEN TRIM(UPPER(BAIRRO_REF)) "
    "ELSE 'AREA RURAL DE MOSSORO' "
    "END"
)

_ZONA_SQL = (
    "CASE "
    "WHEN UPPER(TRIM(COALESCE(ZONA, ''))) = 'RURAL' "
    f"AND TRIM(UPPER(COALESCE(BAIRRO_REF, ''))) IN ({_sql_lista(sorted(BAIRRO_LABELS))}) "
    "AND TRIM(UPPER(COALESCE(BAIRRO_REF, ''))) "
    f"NOT IN ('{RURAL_AGGREGATE_LABEL}', '{MISSING_BAIRRO_LABEL}') "
    "THEN 'Urbana' "
    "WHEN ZONA IS NULL OR TRIM(ZONA) = '' THEN 'Nao informado' "
    "ELSE ZONA "
    "END"
)

# Semana epidemiológica: domingo a sábado; o ano é o da quarta-feira.
# Equivale a srag.data.analytics.filters.epi_week_year.
_ANO_EPI_SQL = (
    "CAST(strftime('%Y', date("
    "DT_SIN_PRI, '-' || strftime('%w', DT_SIN_PRI) || ' days', '+3 days'"
    ")) AS INTEGER)"
)

_SEMANA_EPI_SQL = (
    "CAST(("
    "julianday(date(DT_SIN_PRI, '-' || strftime('%w', DT_SIN_PRI) || ' days')) "
    "- julianday(date("
    "printf('%04d-01-04', _ano_epi), "
    "'-' || strftime('%w', printf('%04d-01-04', _ano_epi)) || ' days'"
    "))"
    ") / 7 AS INTEGER) + 1"
)


_DIMENSAO_PARA_SQL: dict[str, str] = {
    DimensaoID.ANO_EPI.value: "_ano_epi",
    DimensaoID.SEMANA_EPI.value: "_semana_epi",
    DimensaoID.MES.value: "_mes",
    DimensaoID.ANO_NOTIFICACAO.value: "CAST(strftime('%Y', DT_NOTIFIC) AS INTEGER)",
    DimensaoID.BAIRRO.value: "_bairro",
    DimensaoID.ZONA.value: "_zona",
    DimensaoID.SEXO.value: "CS_SEXO",
    DimensaoID.CLASSI_FIN.value: "COALESCE(CLASSI_FIN, 4)",
}


def _expressoes_metricas(metrica: MetricaID) -> tuple[str, str | None]:
    """Retorna (numerador_sql, denominador_sql) fixos por métrica."""
    obitos = "SUM(CASE WHEN EVOLUCAO = 2 THEN 1 ELSE 0 END)"
    encerrados = "SUM(CASE WHEN EVOLUCAO IN (1, 2) THEN 1 ELSE 0 END)"
    uti = "SUM(CASE WHEN UTI = 1 THEN 1 ELSE 0 END)"
    hospitalizados = "SUM(CASE WHEN HOSPITAL = 1 THEN 1 ELSE 0 END)"

    if metrica == MetricaID.CASOS_NOTIFICADOS:
        return "COUNT(*)", None
    if metrica == MetricaID.CASOS_CONFIRMADOS:
        return "SUM(CASE WHEN CLASSI_FIN IN (1, 5) THEN 1 ELSE 0 END)", None
    if metrica == MetricaID.OBITOS_TOTAIS:
        return obitos, None
    if metrica == MetricaID.INTERNACOES_UTI:
        return uti, None
    if metrica == MetricaID.HOSPITALIZACOES_TOTAIS:
        return hospitalizados, None
    if metrica == MetricaID.SUPORTE_VENTILATORIO:
        return "SUM(CASE WHEN SUPORT_VEN IN (1, 2) THEN 1 ELSE 0 END)", None
    if metrica == MetricaID.LETALIDADE_ENCERRADOS:
        return obitos, encerrados
    if metrica == MetricaID.LETALIDADE_NOTIFICADOS:
        return obitos, "COUNT(*)"
    if metrica == MetricaID.TAXA_UTI_HOSPITALIZADOS:
        return uti, hospitalizados
    raise ValueError(f"Expressão para métrica {metrica.value} não mapeada.")


def _filtro_faixa_etaria(faixa: str) -> str:
    # Espelha srag.data.analytics.filters.age_years:
    # TP_IDADE 1=dias, 2=meses, 3=anos; NULL é tratado como anos.
    if faixa == "menor_2":
        return (
            "((TP_IDADE = 3 AND NU_IDADE_N < 2) "
            "OR (TP_IDADE = 2 AND NU_IDADE_N < 24) "
            "OR (TP_IDADE = 1 AND NU_IDADE_N < 730.5) "
            "OR (TP_IDADE IS NULL AND NU_IDADE_N < 2))"
        )
    if faixa == "idoso_60_mais":
        return (
            "((TP_IDADE = 3 AND NU_IDADE_N >= 60) "
            "OR (TP_IDADE = 2 AND NU_IDADE_N >= 720) "
            "OR (TP_IDADE = 1 AND NU_IDADE_N >= 21915) "
            "OR (TP_IDADE IS NULL AND NU_IDADE_N >= 60))"
        )
    raise ValueError(f"Faixa etária desconhecida: {faixa}")


def compilar_consulta_sql(consulta: Consulta) -> tuple[str, list[Any]]:
    """Compila ``Consulta`` para SQL parametrizado, sem concatenar entrada."""
    if not isinstance(consulta, Consulta):
        consulta = Consulta.model_validate(consulta)

    metrica = consulta.metrica
    base = consulta.filtros.periodo.base if consulta.filtros.periodo else "sintomas"
    data_base = "DT_SIN_PRI" if base == "sintomas" else "DT_NOTIFIC"

    where: list[str] = []
    params: list[Any] = []

    if consulta.filtros.anos_epi:
        placeholders = ", ".join(["?"] * len(consulta.filtros.anos_epi))
        where.append(f"_ano_epi IN ({placeholders})")
        params.extend(consulta.filtros.anos_epi)

    if consulta.filtros.periodo is not None:
        where.append(f"{data_base} BETWEEN ? AND ?")
        params.extend(
            [
                consulta.filtros.periodo.de.isoformat(),
                consulta.filtros.periodo.ate.isoformat(),
            ]
        )

    if consulta.filtros.bairros:
        placeholders = ", ".join(["?"] * len(consulta.filtros.bairros))
        where.append(f"_bairro IN ({placeholders})")
        params.extend(consulta.filtros.bairros)

    if consulta.filtros.classi_fin:
        placeholders = ", ".join(["?"] * len(consulta.filtros.classi_fin))
        where.append(f"COALESCE(CLASSI_FIN, 4) IN ({placeholders})")
        params.extend(consulta.filtros.classi_fin)

    for gravidade in consulta.filtros.gravidade:
        if gravidade == "uti":
            where.append("UTI = 1")
        elif gravidade == "internacao":
            where.append("HOSPITAL = 1")
        elif gravidade == "ventilacao":
            where.append("SUPORT_VEN IN (1, 2)")

    if consulta.filtros.sexo:
        where.append("UPPER(TRIM(CS_SEXO)) = ?")
        params.append(consulta.filtros.sexo)

    if consulta.filtros.faixa_etaria:
        where.append(_filtro_faixa_etaria(consulta.filtros.faixa_etaria))

    if consulta.filtros.idade_anos is not None:
        where.append(
            "(CASE WHEN TP_IDADE = 3 OR TP_IDADE IS NULL THEN NU_IDADE_N "
            "WHEN TP_IDADE = 2 THEN CAST(NU_IDADE_N / 12 AS INTEGER) "
            "ELSE 0 END = ?)"
        )
        params.append(consulta.filtros.idade_anos)

    if consulta.filtros.idade_min is not None:
        where.append(
            "(CASE WHEN TP_IDADE = 3 OR TP_IDADE IS NULL THEN NU_IDADE_N "
            "WHEN TP_IDADE = 2 THEN CAST(NU_IDADE_N / 12 AS INTEGER) "
            "ELSE 0 END >= ?)"
        )
        params.append(consulta.filtros.idade_min)

    if consulta.filtros.idade_max is not None:
        where.append(
            "(CASE WHEN TP_IDADE = 3 OR TP_IDADE IS NULL THEN NU_IDADE_N "
            "WHEN TP_IDADE = 2 THEN CAST(NU_IDADE_N / 12 AS INTEGER) "
            "ELSE 0 END <= ?)"
        )
        params.append(consulta.filtros.idade_max)

    numerador_sql, denominador_sql = _expressoes_metricas(metrica)

    dim_sql: list[str] = []
    dim_aliases: list[str] = []
    dim_group_exprs: list[str] = []
    for dimensao in consulta.dimensoes:
        expr = _DIMENSAO_PARA_SQL[dimensao.value]
        dim_sql.append(f"{expr} AS {dimensao.value}")
        dim_aliases.append(dimensao.value)
        dim_group_exprs.append(expr)

    select_parts = list(dim_sql)
    select_parts.append(f"{numerador_sql} AS numerador")
    if denominador_sql is not None:
        select_parts.append(f"{denominador_sql} AS denominador")
    else:
        select_parts.append("NULL AS denominador")
    select_parts.append("COUNT(*) AS _n")

    cte = (
        "WITH base AS ("
        f"SELECT *, {_ANO_EPI_SQL} AS _ano_epi FROM casos_srag"
        "), enr AS ("
        "SELECT *, "
        f"{_SEMANA_EPI_SQL} AS _semana_epi, "
        f"{_BAIRRO_SQL} AS _bairro, "
        f"{_ZONA_SQL} AS _zona, "
        f"strftime('%m', {data_base}) AS _mes "
        "FROM base"
        ")"
    )

    sql = f"{cte} SELECT {', '.join(select_parts)} FROM enr"
    if where:
        sql += f" WHERE {' AND '.join(where)}"
    if dim_group_exprs:
        sql += f" GROUP BY {', '.join(dim_group_exprs)}"
    # Ordenação e limite são aplicados em Python: nenhum identificador ou
    # direção vindo do contrato entra no SQL.
    return sql, params


# ---------------------------------------------------------------------------
# Proveniência e execução
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Proveniencia:
    caminho: str
    sha256: str
    snapshot_ate: str
    snapshot_epi_ate: str
    total_registros: int


_CACHE_PROVENIENCIA: dict[tuple[str, int, int], Proveniencia] = {}


def _sha256(caminho: Path) -> str:
    digest = hashlib.sha256()
    with caminho.open("rb") as fh:
        for bloco in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(bloco)
    return digest.hexdigest()


def obter_proveniencia(db_path: str | Path) -> Proveniencia:
    """Lê metadados e hash do snapshot (cacheado por caminho/mtime/tamanho)."""
    caminho = Path(db_path).expanduser().resolve()
    if not caminho.exists():
        raise FileNotFoundError(f"Snapshot SRAG não encontrado: {caminho}")
    stat = caminho.stat()
    chave = (str(caminho), stat.st_mtime_ns, stat.st_size)
    if chave in _CACHE_PROVENIENCIA:
        return _CACHE_PROVENIENCIA[chave]

    uri = f"file:{caminho}?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=5.0) as conn:
        conn.execute("PRAGMA query_only = ON")
        row = conn.execute(
            "SELECT COUNT(*), MAX(DT_NOTIFIC), MAX(DT_SIN_PRI) FROM casos_srag"
        ).fetchone()
    if row is None:
        raise ValueError("Snapshot sem tabela casos_srag")
    prov = Proveniencia(
        caminho=str(caminho),
        sha256=_sha256(caminho),
        snapshot_ate=row[1] or "",
        snapshot_epi_ate=row[2] or "",
        total_registros=int(row[0] or 0),
    )
    _CACHE_PROVENIENCIA[chave] = prov
    return prov


def _conectar_readonly(db_path: str | Path) -> sqlite3.Connection:
    caminho = Path(db_path).expanduser().resolve()
    uri = f"file:{caminho}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def _aviso(codigo: str, detalhe: str | None = None) -> dict[str, str]:
    aviso = {"codigo": codigo}
    if detalhe:
        aviso["detalhe"] = detalhe
    return aviso


def _valor_metrica(metrica: MetricaID, numerador: Any, denominador: Any) -> float | int | None:
    num = int(numerador or 0)
    if metrica in {
        MetricaID.CASOS_NOTIFICADOS,
        MetricaID.CASOS_CONFIRMADOS,
        MetricaID.OBITOS_TOTAIS,
        MetricaID.INTERNACOES_UTI,
        MetricaID.HOSPITALIZACOES_TOTAIS,
        MetricaID.SUPORTE_VENTILATORIO,
    }:
        return num
    den = int(denominador or 0)
    if den == 0:
        return None
    return round(100.0 * num / den, 2)


def _motivo_denominador_zero(metrica: MetricaID) -> str:
    if metrica == MetricaID.LETALIDADE_ENCERRADOS:
        return "sem_casos_encerrados"
    if metrica == MetricaID.LETALIDADE_NOTIFICADOS:
        return "sem_casos_notificados"
    if metrica == MetricaID.TAXA_UTI_HOSPITALIZADOS:
        return "sem_hospitalizacoes"
    return "denominador_zero"


def _anos_incompletos(snapshot_epi_ate: str) -> set[int]:
    try:
        limite = dt.date.fromisoformat(snapshot_epi_ate)
    except ValueError:
        return set()
    if limite < dt.date(limite.year, 12, 31):
        return {limite.year}
    return set()


def _avaliar_avisos_temporais(
    consulta: Consulta, prov: Proveniencia, hoje: dt.date
) -> list[dict[str, str]]:
    avisos: list[dict[str, str]] = []

    if prov.snapshot_ate:
        try:
            corte = dt.date.fromisoformat(prov.snapshot_ate)
            defasagem = (hoje - corte).days
            if defasagem > LIMIAR_DIAS_DESATUALIZADO:
                avisos.append(
                    _aviso(
                        "dados_desatualizados",
                        f"snapshot até {prov.snapshot_ate} ({defasagem} dias de defasagem)",
                    )
                )
        except ValueError:
            pass

    incompletos = _anos_incompletos(prov.snapshot_epi_ate)
    anos_consultados: set[int] = set(consulta.filtros.anos_epi)
    if consulta.filtros.periodo is not None:
        anos_consultados |= set(
            range(consulta.filtros.periodo.de.year, consulta.filtros.periodo.ate.year + 1)
        )
    atingidos = sorted(anos_consultados & incompletos)
    if atingidos:
        avisos.append(
            _aviso(
                "periodo_incompleto",
                f"ano(s) {atingidos} sem os 12 meses no snapshot "
                f"(última data de sintomas: {prov.snapshot_epi_ate})",
            )
        )
    return avisos


def _ordenar_e_limitar(
    itens: list[dict[str, Any]],
    consulta: Consulta,
    dim_aliases: list[str],
) -> list[dict[str, Any]]:
    if not dim_aliases:
        return itens

    # Ordenação base determinística pelas dimensões (desempate estável).
    itens.sort(key=lambda item: tuple(str(item[d]) for d in dim_aliases))

    if consulta.ordenacao is not None:
        campo = consulta.ordenacao.campo
        itens.sort(
            key=lambda item: (item.get(campo) is None, item.get(campo)),
            reverse=consulta.ordenacao.direcao == "desc",
        )

    if consulta.limite is not None:
        return itens[: consulta.limite]
    return itens


def _resultado_base(
    consulta: Consulta,
    metrica: DefinicaoMetrica,
    prov: Proveniencia,
    *,
    gerado_em: dt.datetime,
) -> dict[str, Any]:
    return {
        "selo": "DADO",
        "contrato_versao": CONTRATO_VERSAO,
        "consulta": consulta.model_dump(mode="json"),
        "metrica": {
            "id": metrica.id,
            "rotulo": metrica.rotulo,
            "unidade": metrica.unidade,
            "tipo": metrica.tipo,
            "fonte_definicao": metrica.fonte_definicao,
        },
        "valor": None,
        "numerador": None,
        "denominador": None,
        "serie": None,
        "motivo": None,
        "metadados": {
            "snapshot": Path(prov.caminho).name,
            "snapshot_sha256": prov.sha256,
            "snapshot_ate": prov.snapshot_ate,
            "snapshot_epi_ate": prov.snapshot_epi_ate,
            "snapshot_registros": prov.total_registros,
            "catalogo_versao": CATALOGO_VERSAO,
            "contrato_versao": CONTRATO_VERSAO,
            "gerado_em": gerado_em.isoformat(),
        },
        "avisos": [],
    }


def _sem_resposta(
    resultado: dict[str, Any], motivo: str, aviso_codigo: str, detalhe: str | None = None
) -> dict[str, Any]:
    resultado["selo"] = "SEM_RESPOSTA"
    resultado["motivo"] = motivo
    resultado["avisos"].append(_aviso(aviso_codigo, detalhe))
    return resultado


def executar_consulta_local(
    consulta: Consulta,
    db_path: str | Path,
    *,
    suprimir_territorial: bool = True,
    hoje: dt.date | None = None,
    agora: dt.datetime | None = None,
) -> dict[str, Any]:
    """Executa a consulta no snapshot 2A e devolve ``ResultadoConsulta``."""
    if not isinstance(consulta, Consulta):
        consulta = Consulta.model_validate(consulta)
    if consulta.escopo.fonte != "2A":
        raise ValueError(
            "executar_consulta_local só executa escopo 2A; use o adaptador 2B."
        )

    metrica = CATALOGO_METRICAS[consulta.metrica.value]
    prov = obter_proveniencia(db_path)
    agora = agora or dt.datetime.now(dt.timezone.utc)
    hoje = hoje or agora.date()

    resultado = _resultado_base(consulta, metrica, prov, gerado_em=agora)
    avisos = _avaliar_avisos_temporais(consulta, prov, hoje)

    sql, params = compilar_consulta_sql(consulta)
    with _conectar_readonly(db_path) as conn:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]

    dim_aliases = [d.value for d in consulta.dimensoes]
    territorial = DimensaoID.BAIRRO.value in dim_aliases or bool(
        consulta.filtros.bairros
    )

    # ------------------------------------------------------------------
    # Resultado escalar
    # ------------------------------------------------------------------
    if not dim_aliases:
        if not rows:
            resultado["valor"] = 0 if metrica.tipo == "contagem" else None
            resultado["motivo"] = "zero_casos"
            resultado["avisos"] = avisos + [_aviso("serie_vazia")]
            resultado["selo"] = "DADO_PARCIAL"
            return resultado

        row = rows[0]
        numerador = row["numerador"]
        denominador = row["denominador"]
        n_registros = int(row.get("_n") or 0)

        if n_registros == 0:
            resultado["valor"] = 0 if metrica.tipo == "contagem" else None
            resultado["motivo"] = "zero_casos"
            resultado["numerador"] = {
                "rotulo": metrica.rotulo_numerador,
                "valor": 0,
            }
            if metrica.tipo in {"taxa", "proporcao"}:
                resultado["denominador"] = {
                    "rotulo": metrica.rotulo_denominador,
                    "valor": 0,
                }
                resultado["motivo"] = _motivo_denominador_zero(consulta.metrica)
                resultado["selo"] = "SEM_RESPOSTA"
                avisos.append(
                    _aviso("denominador_zero", _motivo_denominador_zero(consulta.metrica))
                )
            resultado["avisos"] = avisos
            if resultado["selo"] != "SEM_RESPOSTA":
                resultado["selo"] = "DADO_PARCIAL" if avisos else "DADO"
            return resultado

        if territorial and n_registros < LIMIAR_K_ANONIMATO:
            if suprimir_territorial:
                resultado["numerador"] = {
                    "rotulo": metrica.rotulo_numerador,
                    "valor": None,
                }
                resultado["avisos"] = avisos
                return _sem_resposta(
                    resultado,
                    "supressao_territorial",
                    "supressao_territorial",
                    f"célula com {n_registros} registro(s) < k={LIMIAR_K_ANONIMATO}",
                )
            avisos.append(
                _aviso(
                    "celula_pequena",
                    f"célula com {n_registros} registro(s) < k={LIMIAR_K_ANONIMATO}",
                )
            )

        valor = _valor_metrica(consulta.metrica, numerador, denominador)
        resultado["valor"] = valor
        resultado["numerador"] = {
            "rotulo": metrica.rotulo_numerador,
            "valor": int(numerador or 0),
        }
        if metrica.tipo in {"taxa", "proporcao"}:
            den = int(denominador or 0)
            resultado["denominador"] = {
                "rotulo": metrica.rotulo_denominador,
                "valor": den,
            }
            if den == 0:
                avisos.append(
                    _aviso("denominador_zero", _motivo_denominador_zero(consulta.metrica))
                )
                resultado["motivo"] = _motivo_denominador_zero(consulta.metrica)
                resultado["selo"] = "SEM_RESPOSTA"
            elif den < LIMIAR_DENOMINADOR_PEQUENO:
                avisos.append(
                    _aviso(
                        "denominador_pequeno",
                        f"denominador {den} < {LIMIAR_DENOMINADOR_PEQUENO}; "
                        "valor não suprimido por decisão de produto",
                    )
                )

        resultado["avisos"] = avisos
        if resultado["selo"] != "SEM_RESPOSTA":
            resultado["selo"] = "DADO_PARCIAL" if avisos else "DADO"
        return resultado

    # ------------------------------------------------------------------
    # Série
    # ------------------------------------------------------------------
    serie: list[dict[str, Any]] = []
    suprimidos = 0
    celulas_pequenas = 0
    for row in rows:
        n_registros = int(row.get("_n") or 0)
        if territorial and n_registros < LIMIAR_K_ANONIMATO:
            if suprimir_territorial:
                suprimidos += 1
                continue
            elif n_registros > 0:
                celulas_pequenas += 1
        item: dict[str, Any] = {d: row[d] for d in dim_aliases}
        item["valor"] = _valor_metrica(
            consulta.metrica, row["numerador"], row["denominador"]
        )
        serie.append(item)

    if suprimidos:
        avisos.append(
            _aviso(
                "supressao_territorial",
                f"{suprimidos} célula(s) de bairro suprimida(s) por k={LIMIAR_K_ANONIMATO}",
            )
        )
    if celulas_pequenas:
        avisos.append(
            _aviso(
                "celula_pequena",
                f"{celulas_pequenas} célula(s) com registros < k={LIMIAR_K_ANONIMATO}",
            )
        )

    serie = _ordenar_e_limitar(serie, consulta, dim_aliases)
    resultado["serie"] = serie
    resultado["avisos"] = avisos

    if not serie:
        if suprimidos:
            return _sem_resposta(
                resultado,
                "supressao_territorial",
                "supressao_territorial",
                "todas as células foram suprimidas",
            )
        resultado["valor"] = 0 if metrica.tipo == "contagem" else None
        resultado["motivo"] = "zero_casos"
        avisos.append(_aviso("serie_vazia"))
        resultado["selo"] = "DADO_PARCIAL"
        return resultado

    resultado["selo"] = "DADO_PARCIAL" if avisos else "DADO"
    return resultado


def obter_tool_definition_srag() -> dict[str, Any]:
    """Retorna a definição formal da ferramenta consultar_dados_srag compatível com OpenAI Tool Calling."""
    schema = Consulta.model_json_schema()
    return {
        "type": "function",
        "function": {
            "name": "consultar_dados_srag",
            "description": (
                "Consulta indicadores epidemiológicos agregados e séries temporais de SRAG em Mossoró (2020-2025). "
                "Calcula métricas como casos notificados, confirmados, óbitos, internações em UTI, "
                "suporte ventilatório e taxas de letalidade oficial (óbitos/encerrados), aplicando "
                "filtros por tempo epidemiológico (ano_epi), território (bairros oficiais), sexo, gravidade e idades."
            ),
            "parameters": schema,
        },
    }

