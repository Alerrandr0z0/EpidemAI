"""Catálogo semântico tipado, âncoras documentais por família e contratos de Blueprint v7 (ADR-007)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any
import unicodedata

from .acervo_documental_v7 import (
    auditar_filtragem_acervo_2024,
    carregar_paragrafos_acervo_2024,
    classificar_elegibilidade_bloco,
)
from .coletar_localidades_ibge_v7 import CAMINHO_SNAPSHOT_PADRAO as _CAMINHO_SNAPSHOT_IBGE
from .coletar_localidades_ibge_v7 import calcular_sha256_conteudo_ibge
from .tempo_canonico_v7 import (
    ENVELOPES_TEMPORAIS_POR_PAPEL,
    PeriodoCanonico,
    gerar_periodos_canonicos_referencia,
    inferir_inicio_periodo_texto,
    sortear_periodo_canonico,
)

PAPEIS_OFICIAIS_RECURSOS: tuple[str, ...] = (
    "treino",
    "dev_interno",
    "dev_calibracao",
    "holdout_externo",
    "dev_cal_limiares",
    "reserva_confirmatoria",
)

DECISOES_VALIDAS_K5: tuple[str, ...] = (
    "executar",
    "clarificar",
    "fora_escopo",
    "nao_respondível",
    "documental",
)

ESTILOS_SUPERFICIE: tuple[str, ...] = (
    "telegrafico_chat",
    "coloquial_tecnico",
    "formal_institucional",
    "indireto_eliptico_historico",
)

DENSIDADES_SLOTS: tuple[str, ...] = ("minima", "media", "completa", "eliptica_historico")

MODOS_RELACAO_DISCURSO: tuple[str, ...] = ("explicita", "implicita")

EXPRESSOES_CONECTIVO_EXPLICITO_PROIBIDAS_IMPLICITA: tuple[str, ...] = (
    "com base nisso",
    "com base nesse",
    "com base nessa",
    "a partir disso",
    "a partir desse resultado",
    "a partir dessa resposta",
    "considerando esse resultado",
    "considerando essa resposta",
    "e depois,",
    "em seguida,",
    "na sequência,",
)

CANAL_POR_ESTILO: dict[str, tuple[str, ...]] = {
    "telegrafico_chat": ("whatsapp_plantao", "barra_busca_bi"),
    "coloquial_tecnico": ("chat_tecnico_vigilancia", "mensagem_equipe_upa"),
    "formal_institucional": ("email_cievs", "relatorio_boletim_ses"),
    "indireto_eliptico_historico": ("dialogo_multiturno", "acompanhamento_analitico"),
}

PESOS_PARTICIONAMENTO_PADRAO: dict[str, int] = {
    "treino": 55,
    "dev_interno": 10,
    "dev_calibracao": 10,
    "holdout_externo": 10,
    "dev_cal_limiares": 5,
    "reserva_confirmatoria": 10,
}

_METRICAS_BASE_NOTIFICACAO: tuple[str, ...] = (
    "total absoluto de notificações",
    "número de óbitos confirmados",
    "taxa de mortalidade por 100 mil habitantes",
    "incidência acumulada",
    "distribuição por faixa etária",
    "série semanal comparada ao ano anterior",
    "percentual de encerramento oportuno em 60 dias",
)

_METRICAS_COLETA_LAB: tuple[str, ...] = (
    "mediana de dias entre sintomas e coleta",
)

_METRICAS_INTERNACAO_HOSPITALAR: tuple[str, ...] = (
    "taxa de letalidade hospitalar",
)

_METRICAS_UTI: tuple[str, ...] = (
    "proporção de internações em UTI",
)

_METRICAS_INTERNACAO: tuple[str, ...] = _METRICAS_INTERNACAO_HOSPITALAR + _METRICAS_UTI


@dataclass(frozen=True)
class SubgrupoCatalogo:
    """Subgrupo estratificável ancorado nos dicionários SIVEP-Gripe e SINAN-NET/Online."""

    texto: str
    dimensao: str
    camada: str
    tem_denominador_populacional: bool
    escopo_agravos: frozenset[str]
    faixa_etaria_estreita: bool = False
    bloqueia_metricas: frozenset[str] = frozenset()
    inicio_vigencia: date | None = None


_AGRAVOS_RESPIRATORIO: frozenset[str] = frozenset(
    {"SRAG", "influenza A", "COVID-19", "vírus sincicial respiratório (VSR)"},
)
_AGRAVOS_SINAN: frozenset[str] = frozenset(
    {
        "dengue",
        "chikungunya",
        "Zika",
        "febre amarela",
        "sarampo",
        "rubéola",
        "meningite meningocócica",
        "tuberculose pulmonar",
        "hanseníase",
        "leptospirose",
        "malária",
        "coqueluche",
        "hepatite A",
        "hepatite B",
    },
)
_AGRAVOS_TODOS: frozenset[str] = _AGRAVOS_RESPIRATORIO | _AGRAVOS_SINAN
_AGRAVOS_SEM_VSR: frozenset[str] = _AGRAVOS_TODOS - {"vírus sincicial respiratório (VSR)"}
_AGRAVOS_ARBOVIROSE_ONLINE: frozenset[str] = frozenset({"dengue", "chikungunya", "Zika"})
_AGRAVOS_DENGUE_CHIK: frozenset[str] = frozenset({"dengue", "chikungunya"})
_AGRAVOS_ZONA: frozenset[str] = _AGRAVOS_TODOS - _AGRAVOS_ARBOVIROSE_ONLINE

AGRAVOS_SEM_BAIRRO_EXPORT: frozenset[str] = _AGRAVOS_ARBOVIROSE_ONLINE
GRANULARIDADES_BAIRRO: frozenset[str] = frozenset({"bairro", "bairro_municipio"})

_BLOQUEIO_PCR: frozenset[str] = frozenset({"taxa de positividade em RT-PCR"})
_BLOQUEIO_UTI: frozenset[str] = frozenset({"proporção de internações em UTI"})

SUBGRUPOS_CATALOGO: tuple[SubgrupoCatalogo, ...] = (
    # --- Camada A: Núcleo Comum (SINAN + SIVEP-Gripe) ---
    SubgrupoCatalogo("pessoas do sexo masculino", "sexo", "A_comum", True, _AGRAVOS_TODOS),
    SubgrupoCatalogo("pessoas do sexo feminino", "sexo", "A_comum", True, _AGRAVOS_TODOS),
    SubgrupoCatalogo("menores de 1 ano", "faixa_etaria", "A_comum", True, _AGRAVOS_TODOS, faixa_etaria_estreita=True),
    SubgrupoCatalogo("crianças de 1 a 4 anos", "faixa_etaria", "A_comum", True, _AGRAVOS_TODOS, faixa_etaria_estreita=True),
    SubgrupoCatalogo("crianças menores de 5 anos", "faixa_etaria", "A_comum", True, _AGRAVOS_TODOS, faixa_etaria_estreita=True),
    SubgrupoCatalogo("crianças de 5 a 11 anos", "faixa_etaria", "A_comum", True, _AGRAVOS_TODOS, faixa_etaria_estreita=True),
    SubgrupoCatalogo("adolescentes de 12 a 17 anos", "faixa_etaria", "A_comum", True, _AGRAVOS_TODOS, faixa_etaria_estreita=True),
    SubgrupoCatalogo("adultos de 18 a 59 anos", "faixa_etaria", "A_comum", True, _AGRAVOS_TODOS, faixa_etaria_estreita=False),
    SubgrupoCatalogo("idosos acima de 60 anos", "faixa_etaria", "A_comum", True, _AGRAVOS_TODOS, faixa_etaria_estreita=False),
    SubgrupoCatalogo("idosos com 80 anos ou mais", "faixa_etaria", "A_comum", True, _AGRAVOS_TODOS, faixa_etaria_estreita=True),
    SubgrupoCatalogo("população branca", "raca_cor", "A_comum", True, _AGRAVOS_TODOS),
    SubgrupoCatalogo("população preta", "raca_cor", "A_comum", True, _AGRAVOS_TODOS),
    SubgrupoCatalogo("população parda", "raca_cor", "A_comum", True, _AGRAVOS_TODOS),
    SubgrupoCatalogo("população amarela", "raca_cor", "A_comum", True, _AGRAVOS_TODOS),
    SubgrupoCatalogo("população indígena", "raca_cor", "A_comum", True, _AGRAVOS_TODOS),
    SubgrupoCatalogo("pessoas sem escolaridade", "escolaridade", "A_comum", False, _AGRAVOS_TODOS),
    SubgrupoCatalogo("pessoas com ensino fundamental", "escolaridade", "A_comum", False, _AGRAVOS_TODOS),
    SubgrupoCatalogo("pessoas com ensino médio", "escolaridade", "A_comum", False, _AGRAVOS_TODOS),
    SubgrupoCatalogo("pessoas com ensino superior", "escolaridade", "A_comum", False, _AGRAVOS_SEM_VSR),
    SubgrupoCatalogo("gestantes", "gestacao", "A_comum", False, _AGRAVOS_SEM_VSR),
    SubgrupoCatalogo("gestantes no 1º trimestre", "gestacao", "A_comum", False, _AGRAVOS_SEM_VSR),
    SubgrupoCatalogo("gestantes no 2º trimestre", "gestacao", "A_comum", False, _AGRAVOS_SEM_VSR),
    SubgrupoCatalogo("gestantes no 3º trimestre", "gestacao", "A_comum", False, _AGRAVOS_SEM_VSR),
    SubgrupoCatalogo("residentes em zona urbana", "zona", "A_comum", True, _AGRAVOS_ZONA),
    SubgrupoCatalogo("residentes em zona rural", "zona", "A_comum", True, _AGRAVOS_ZONA),
    SubgrupoCatalogo("residentes em zona periurbana", "zona", "A_comum", False, _AGRAVOS_ZONA),
    SubgrupoCatalogo(
        "casos confirmados por critério laboratorial",
        "criterio",
        "A_comum",
        False,
        _AGRAVOS_TODOS - {"tuberculose pulmonar", "hanseníase"},
        bloqueia_metricas=_BLOQUEIO_PCR,
    ),
    SubgrupoCatalogo(
        "casos confirmados por critério clínico-epidemiológico",
        "criterio",
        "A_comum",
        False,
        _AGRAVOS_TODOS - {"tuberculose pulmonar", "hanseníase", "malária"},
        bloqueia_metricas=_BLOQUEIO_PCR,
    ),
    # --- Camada B: Bloco SINAN (Não-Respiratório) ---
    SubgrupoCatalogo("casos autóctones do município", "autoctonia", "B_sinan", False, _AGRAVOS_SINAN),
    SubgrupoCatalogo("casos importados (não autóctones)", "autoctonia", "B_sinan", False, _AGRAVOS_SINAN),
    SubgrupoCatalogo("casos relacionados ao trabalho", "trabalho", "B_sinan", False, _AGRAVOS_SINAN),
    # --- Camada C: Bloco Arboviroses (SINAN Online) ---
    SubgrupoCatalogo("pacientes com doença hematológica", "comorbidade", "C_arbovirose", False, _AGRAVOS_DENGUE_CHIK),
    SubgrupoCatalogo("pacientes com hepatopatia", "comorbidade", "C_arbovirose", False, _AGRAVOS_DENGUE_CHIK),
    SubgrupoCatalogo("pacientes com hipertensão arterial", "comorbidade", "C_arbovirose", False, _AGRAVOS_DENGUE_CHIK),
    SubgrupoCatalogo("pacientes com doença ácido-péptica", "comorbidade", "C_arbovirose", False, _AGRAVOS_DENGUE_CHIK),
    SubgrupoCatalogo("pacientes com doença autoimune", "comorbidade", "C_arbovirose", False, _AGRAVOS_DENGUE_CHIK),
    SubgrupoCatalogo(
        "casos que evoluíram com hospitalização",
        "hospitalizacao_arbovirose",
        "C_arbovirose",
        False,
        _AGRAVOS_DENGUE_CHIK,
        bloqueia_metricas=frozenset({"taxa de letalidade hospitalar"}),
    ),
    SubgrupoCatalogo(
        "profissionais de saúde",
        "ocupacao",
        "C_arbovirose",
        False,
        _AGRAVOS_ARBOVIROSE_ONLINE | (_AGRAVOS_RESPIRATORIO - {"vírus sincicial respiratório (VSR)"}),
    ),
    SubgrupoCatalogo("casos de dengue com sorotipo DENV-1", "clinica_dengue", "C_arbovirose", False, frozenset({"dengue"}), bloqueia_metricas=_BLOQUEIO_PCR),
    SubgrupoCatalogo("casos de dengue com sorotipo DENV-2", "clinica_dengue", "C_arbovirose", False, frozenset({"dengue"}), bloqueia_metricas=_BLOQUEIO_PCR),
    SubgrupoCatalogo("casos de dengue com sorotipo DENV-3", "clinica_dengue", "C_arbovirose", False, frozenset({"dengue"}), bloqueia_metricas=_BLOQUEIO_PCR),
    SubgrupoCatalogo("casos de dengue com sorotipo DENV-4", "clinica_dengue", "C_arbovirose", False, frozenset({"dengue"}), bloqueia_metricas=_BLOQUEIO_PCR),
    SubgrupoCatalogo("casos de dengue com sinais de alarme", "clinica_dengue", "C_arbovirose", False, frozenset({"dengue"})),
    SubgrupoCatalogo("casos de dengue grave", "clinica_dengue", "C_arbovirose", False, frozenset({"dengue"})),
    SubgrupoCatalogo("casos de chikungunya na fase aguda", "fase_chikungunya", "C_arbovirose", False, frozenset({"chikungunya"})),
    SubgrupoCatalogo("casos de chikungunya na fase crônica", "fase_chikungunya", "C_arbovirose", False, frozenset({"chikungunya"})),
    # --- Camada D: Bloco SIVEP-Gripe (respiratorio) ---
    SubgrupoCatalogo("membros de povos e comunidades tradicionais", "comunidade_tradicional", "D_sivep", False, _AGRAVOS_RESPIRATORIO),
    SubgrupoCatalogo("casos nosocomiais (infecção hospitalar)", "nosocomial", "D_sivep", False, _AGRAVOS_RESPIRATORIO),
    SubgrupoCatalogo("puérperas até 45 dias pós-parto", "puerperio", "D_sivep", False, _AGRAVOS_RESPIRATORIO - {"vírus sincicial respiratório (VSR)"}),
    SubgrupoCatalogo("pacientes com comorbidades cardiovasculares", "comorbidade", "D_sivep", False, _AGRAVOS_RESPIRATORIO),
    SubgrupoCatalogo("pacientes com doença hematológica crônica", "comorbidade", "D_sivep", False, _AGRAVOS_RESPIRATORIO),
    SubgrupoCatalogo("pessoas com síndrome de Down", "comorbidade", "D_sivep", False, _AGRAVOS_RESPIRATORIO),
    SubgrupoCatalogo("pacientes com doença hepática crônica", "comorbidade", "D_sivep", False, _AGRAVOS_RESPIRATORIO),
    SubgrupoCatalogo("pacientes com asma", "comorbidade", "D_sivep", False, _AGRAVOS_RESPIRATORIO),
    SubgrupoCatalogo("pacientes com diabetes mellitus", "comorbidade", "D_sivep", False, _AGRAVOS_RESPIRATORIO | _AGRAVOS_DENGUE_CHIK),
    SubgrupoCatalogo("pacientes com doença neurológica crônica", "comorbidade", "D_sivep", False, _AGRAVOS_RESPIRATORIO),
    SubgrupoCatalogo("pacientes com pneumopatia crônica", "comorbidade", "D_sivep", False, _AGRAVOS_RESPIRATORIO),
    SubgrupoCatalogo("pessoas vivendo com imunossupressão", "comorbidade", "D_sivep", False, _AGRAVOS_RESPIRATORIO),
    SubgrupoCatalogo("pacientes com doença renal crônica", "comorbidade", "D_sivep", False, _AGRAVOS_RESPIRATORIO | _AGRAVOS_DENGUE_CHIK),
    SubgrupoCatalogo("pacientes com obesidade", "comorbidade", "D_sivep", False, _AGRAVOS_RESPIRATORIO),
    SubgrupoCatalogo("pacientes tabagistas", "comorbidade", "D_sivep", False, _AGRAVOS_RESPIRATORIO - {"vírus sincicial respiratório (VSR)"}),
    SubgrupoCatalogo("casos hospitalizados em leito de UTI", "gravidade_sivep", "D_sivep", False, _AGRAVOS_RESPIRATORIO, bloqueia_metricas=_BLOQUEIO_UTI),
    SubgrupoCatalogo("pacientes em suporte ventilatório invasivo", "gravidade_sivep", "D_sivep", False, _AGRAVOS_RESPIRATORIO, bloqueia_metricas=_BLOQUEIO_UTI),
    SubgrupoCatalogo("pacientes em suporte ventilatório não invasivo", "gravidade_sivep", "D_sivep", False, _AGRAVOS_RESPIRATORIO, bloqueia_metricas=_BLOQUEIO_UTI),
    SubgrupoCatalogo("casos vinculados a surto de síndrome gripal", "surto_codetec_sivep", "D_sivep", False, _AGRAVOS_RESPIRATORIO),
    SubgrupoCatalogo("casos com co-detecção viral", "surto_codetec_sivep", "D_sivep", False, _AGRAVOS_RESPIRATORIO),
    SubgrupoCatalogo("pacientes vacinados contra influenza na última campanha", "bloco_influenza", "D_sivep", False, frozenset({"SRAG", "influenza A"})),
    SubgrupoCatalogo("pacientes tratados com antiviral para gripe", "bloco_influenza", "D_sivep", False, frozenset({"SRAG", "influenza A"})),
    SubgrupoCatalogo("trabalhadores com contato direto com aves ou suínos", "bloco_influenza", "D_sivep", False, frozenset({"SRAG", "influenza A"})),
    SubgrupoCatalogo("casos de influenza A subtipo H1N1pdm09", "bloco_influenza", "D_sivep", False, frozenset({"SRAG", "influenza A"}), bloqueia_metricas=_BLOQUEIO_PCR),
    SubgrupoCatalogo("casos de influenza A subtipo H3N2", "bloco_influenza", "D_sivep", False, frozenset({"SRAG", "influenza A"}), bloqueia_metricas=_BLOQUEIO_PCR),
    SubgrupoCatalogo(
        "pacientes vacinados contra COVID-19",
        "bloco_covid",
        "D_sivep",
        False,
        frozenset({"SRAG", "COVID-19"}),
        inicio_vigencia=date(2021, 1, 17),
    ),
    SubgrupoCatalogo(
        "pacientes com dose de reforço bivalente contra COVID-19",
        "bloco_covid",
        "D_sivep",
        False,
        frozenset({"SRAG", "COVID-19"}),
        inicio_vigencia=date(2023, 2, 27),
    ),
    SubgrupoCatalogo(
        "pacientes tratados com antiviral para COVID-19",
        "bloco_covid",
        "D_sivep",
        False,
        frozenset({"SRAG", "COVID-19"}),
        inicio_vigencia=date(2022, 5, 4),
    ),
    SubgrupoCatalogo(
        "casos de variante Ômicron de SARS-CoV-2",
        "bloco_covid",
        "D_sivep",
        False,
        frozenset({"SRAG", "COVID-19"}),
        bloqueia_metricas=_BLOQUEIO_PCR,
        inicio_vigencia=date(2021, 11, 26),
    ),
    SubgrupoCatalogo(
        "casos de possível reinfecção por COVID-19",
        "bloco_covid",
        "D_sivep",
        False,
        frozenset({"SRAG", "COVID-19"}),
        inicio_vigencia=date(2021, 1, 1),
    ),
)

SUBGRUPOS_POR_TEXTO: dict[str, SubgrupoCatalogo] = {sg.texto: sg for sg in SUBGRUPOS_CATALOGO}
if len(SUBGRUPOS_POR_TEXTO) != len(SUBGRUPOS_CATALOGO):
    raise ValueError("SUBGRUPOS_CATALOGO contém textos duplicados")


def _subgrupos_para_agravo(agravo: str) -> tuple[str, ...]:
    return tuple(sg.texto for sg in SUBGRUPOS_CATALOGO if agravo in sg.escopo_agravos)


@dataclass(frozen=True)
class PerfilAgravo:
    """Perfil semântico de agravo com métricas, subgrupos e aliases documentais compatíveis."""

    nome: str
    grupo_sindromico: str
    aliases_busca: tuple[str, ...]
    metricas_compativeis: tuple[str, ...]
    subgrupos_compativeis: tuple[str, ...]


PERFIS_AGRAVOS: tuple[PerfilAgravo, ...] = (
    PerfilAgravo(
        nome="SRAG",
        grupo_sindromico="respiratorio",
        aliases_busca=("srag", "síndrome respiratória aguda grave"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_COLETA_LAB + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR", "excesso de internações respiratórias"),
        subgrupos_compativeis=_subgrupos_para_agravo("SRAG"),
    ),
    PerfilAgravo(
        nome="influenza A",
        grupo_sindromico="respiratorio",
        aliases_busca=("influenza", "gripe"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_COLETA_LAB + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR", "excesso de internações respiratórias"),
        subgrupos_compativeis=_subgrupos_para_agravo("influenza A"),
    ),
    PerfilAgravo(
        nome="COVID-19",
        grupo_sindromico="respiratorio",
        aliases_busca=("covid-19", "sars-cov-2", "coronavírus"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_COLETA_LAB + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR", "excesso de internações respiratórias"),
        subgrupos_compativeis=_subgrupos_para_agravo("COVID-19"),
    ),
    PerfilAgravo(
        nome="vírus sincicial respiratório (VSR)",
        grupo_sindromico="respiratorio",
        aliases_busca=("vírus sincicial respiratório", "vsr"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_COLETA_LAB + _METRICAS_INTERNACAO + ("taxa de positividade em RT-PCR", "excesso de internações respiratórias"),
        subgrupos_compativeis=_subgrupos_para_agravo("vírus sincicial respiratório (VSR)"),
    ),
    PerfilAgravo(
        nome="dengue",
        grupo_sindromico="arbovirose",
        aliases_busca=("dengue",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_COLETA_LAB + _METRICAS_INTERNACAO_HOSPITALAR + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_subgrupos_para_agravo("dengue"),
    ),
    PerfilAgravo(
        nome="chikungunya",
        grupo_sindromico="arbovirose",
        aliases_busca=("chikungunya",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + _METRICAS_COLETA_LAB + _METRICAS_INTERNACAO_HOSPITALAR + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_subgrupos_para_agravo("chikungunya"),
    ),
    PerfilAgravo(
        nome="Zika",
        grupo_sindromico="arbovirose",
        aliases_busca=("zika",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO,
        subgrupos_compativeis=_subgrupos_para_agravo("Zika"),
    ),
    PerfilAgravo(
        nome="febre amarela",
        grupo_sindromico="arbovirose",
        aliases_busca=("febre amarela",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_subgrupos_para_agravo("febre amarela"),
    ),
    PerfilAgravo(
        nome="sarampo",
        grupo_sindromico="imunoprevenivel",
        aliases_busca=("sarampo",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_subgrupos_para_agravo("sarampo"),
    ),
    PerfilAgravo(
        nome="rubéola",
        grupo_sindromico="imunoprevenivel",
        aliases_busca=("rubéola", "rubeola"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_subgrupos_para_agravo("rubéola"),
    ),
    PerfilAgravo(
        nome="meningite meningocócica",
        grupo_sindromico="imunoprevenivel",
        aliases_busca=("meningite", "meningocócica", "meningococo"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_subgrupos_para_agravo("meningite meningocócica"),
    ),
    PerfilAgravo(
        nome="tuberculose pulmonar",
        grupo_sindromico="cronico_infeccioso",
        aliases_busca=("tuberculose",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO,
        subgrupos_compativeis=_subgrupos_para_agravo("tuberculose pulmonar"),
    ),
    PerfilAgravo(
        nome="hanseníase",
        grupo_sindromico="cronico_infeccioso",
        aliases_busca=("hanseníase", "hanseniase"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO,
        subgrupos_compativeis=_subgrupos_para_agravo("hanseníase"),
    ),
    PerfilAgravo(
        nome="leptospirose",
        grupo_sindromico="zoonose",
        aliases_busca=("leptospirose",),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO,
        subgrupos_compativeis=_subgrupos_para_agravo("leptospirose"),
    ),
    PerfilAgravo(
        nome="malária",
        grupo_sindromico="zoonose",
        aliases_busca=("malária", "malaria"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO,
        subgrupos_compativeis=_subgrupos_para_agravo("malária"),
    ),
    PerfilAgravo(
        nome="coqueluche",
        grupo_sindromico="imunoprevenivel",
        aliases_busca=("coqueluche", "pertussis"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO + ("taxa de positividade em RT-PCR",),
        subgrupos_compativeis=_subgrupos_para_agravo("coqueluche"),
    ),
    PerfilAgravo(
        nome="hepatite A",
        grupo_sindromico="hepatico",
        aliases_busca=("hepatite a", "hepatites virais"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO,
        subgrupos_compativeis=_subgrupos_para_agravo("hepatite A"),
    ),
    PerfilAgravo(
        nome="hepatite B",
        grupo_sindromico="hepatico",
        aliases_busca=("hepatite b", "hepatites virais"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO,
        subgrupos_compativeis=_subgrupos_para_agravo("hepatite B"),
    ),
)

AGRAVOS_POR_NOME: dict[str, PerfilAgravo] = {p.nome: p for p in PERFIS_AGRAVOS}
AGRAVOS_CATALOGO: tuple[str, ...] = tuple(p.nome for p in PERFIS_AGRAVOS)
METRICAS_EXECUCAO: tuple[str, ...] = (
    _METRICAS_BASE_NOTIFICACAO
    + _METRICAS_COLETA_LAB
    + _METRICAS_INTERNACAO
    + ("taxa de positividade em RT-PCR", "excesso de internações respiratórias")
)
SUBGRUPOS_EPIDEMIO: tuple[str, ...] = tuple(sg.texto for sg in SUBGRUPOS_CATALOGO)


METRICAS_TAXA_POPULACIONAL: frozenset[str] = frozenset(
    {"taxa de mortalidade por 100 mil habitantes", "incidência acumulada"},
)
SUBGRUPOS_SEM_DENOMINADOR_POPULACIONAL: frozenset[str] = frozenset(
    sg.texto for sg in SUBGRUPOS_CATALOGO if not sg.tem_denominador_populacional
)
GRANULARIDADES_SEM_DENOMINADOR_POPULACIONAL: frozenset[str] = GRANULARIDADES_BAIRRO
EXCLUSOES_METRICA_SUBGRUPO: dict[str, frozenset[str]] = {
    "proporção de internações em UTI": frozenset(
        sg.texto for sg in SUBGRUPOS_CATALOGO if "proporção de internações em UTI" in sg.bloqueia_metricas
    ),
    "taxa de positividade em RT-PCR": frozenset(
        sg.texto for sg in SUBGRUPOS_CATALOGO if "taxa de positividade em RT-PCR" in sg.bloqueia_metricas
    ),
    "taxa de letalidade hospitalar": frozenset(
        sg.texto for sg in SUBGRUPOS_CATALOGO if "taxa de letalidade hospitalar" in sg.bloqueia_metricas
    ),
    "distribuição por faixa etária": frozenset(
        sg.texto for sg in SUBGRUPOS_CATALOGO if sg.faixa_etaria_estreita
    ),
}
_EXCLUSOES_SINAN_BASE: frozenset[str] = (
    frozenset(_METRICAS_INTERNACAO)
    | frozenset(_METRICAS_COLETA_LAB)
    | frozenset({"excesso de internações respiratórias"})
)
EXCLUSOES_METRICA_POR_GRUPO_SINDROMICO: dict[str, frozenset[str]] = {
    "arbovirose": frozenset({"excesso de internações respiratórias", "proporção de internações em UTI"}),
    "imunoprevenivel": _EXCLUSOES_SINAN_BASE,
    "cronico_infeccioso": _EXCLUSOES_SINAN_BASE | frozenset({"taxa de positividade em RT-PCR"}),
    "zoonose": _EXCLUSOES_SINAN_BASE | frozenset({"taxa de positividade em RT-PCR"}),
    "hepatico": _EXCLUSOES_SINAN_BASE | frozenset({"taxa de positividade em RT-PCR"}),
}
EXCLUSOES_METRICA_POR_AGRAVO: dict[str, frozenset[str]] = {
    "rubéola": _EXCLUSOES_SINAN_BASE,
    "hanseníase": _EXCLUSOES_SINAN_BASE | frozenset({"taxa de positividade em RT-PCR"}),
    "Zika": _EXCLUSOES_SINAN_BASE | frozenset({"taxa de positividade em RT-PCR"}),
    "febre amarela": _EXCLUSOES_SINAN_BASE,
}


def _validar_vigencia_subgrupo(sg: SubgrupoCatalogo, inicio_periodo: date | None) -> str | None:
    if sg.inicio_vigencia is not None and inicio_periodo is not None and inicio_periodo < sg.inicio_vigencia:
        return (
            f"subgrupo {sg.texto!r} anacrônico para data de início {inicio_periodo.isoformat()} "
            f"(início da vigência: {sg.inicio_vigencia.isoformat()})"
        )
    return None


def _validar_subgrupo_compat(
    perfil: PerfilAgravo,
    metrica: str,
    subgrupo: str,
    *,
    inicio_periodo: date | None = None,
) -> tuple[bool, str | None]:
    sg = SUBGRUPOS_POR_TEXTO.get(subgrupo)
    if subgrupo not in perfil.subgrupos_compativeis or sg is None:
        return False, f"subgrupo {subgrupo!r} incompatível com agravo {perfil.nome!r}"
    erro_vig = _validar_vigencia_subgrupo(sg, inicio_periodo)
    if erro_vig is not None:
        return False, erro_vig
    if metrica in sg.bloqueia_metricas or subgrupo in EXCLUSOES_METRICA_SUBGRUPO.get(metrica, frozenset()):
        return False, f"redundância métrica×subgrupo: {metrica!r} com {subgrupo!r}"
    if metrica == "distribuição por faixa etária" and sg.faixa_etaria_estreita:
        return False, f"redundância distribuição etária×faixa estreita: {subgrupo!r}"
    if metrica in METRICAS_TAXA_POPULACIONAL and not sg.tem_denominador_populacional:
        return False, f"taxa {metrica!r} sem denominador populacional para subgrupo {subgrupo!r}"
    return True, None


def combinacao_executar_compativel(
    agravo: str,
    metrica: str,
    *,
    subgrupo: str | None = None,
    granularidade_local: str | None = None,
    inicio_periodo: date | None = None,
) -> tuple[bool, str | None]:
    """Valida compatibilidade epidemiológica, de schema e de denominador em ``executar``."""
    perfil = AGRAVOS_POR_NOME.get(agravo)
    if perfil is None:
        return False, f"agravo desconhecido: {agravo!r}"
    excl_grupo = EXCLUSOES_METRICA_POR_GRUPO_SINDROMICO.get(perfil.grupo_sindromico, frozenset())
    excl_ag = EXCLUSOES_METRICA_POR_AGRAVO.get(agravo, frozenset())
    if metrica not in perfil.metricas_compativeis or metrica in excl_grupo or metrica in excl_ag:
        return False, f"métrica {metrica!r} incompatível com agravo {agravo!r}"
    if granularidade_local in GRANULARIDADES_SEM_DENOMINADOR_POPULACIONAL and metrica in METRICAS_TAXA_POPULACIONAL:
        return False, f"taxa populacional {metrica!r} sem denominador em {granularidade_local!r}"
    if agravo in AGRAVOS_SEM_BAIRRO_EXPORT and granularidade_local in GRANULARIDADES_BAIRRO:
        return False, f"granularidade {granularidade_local!r} indisponível no export de {agravo!r} (sem NM_BAIRRO)"
    if subgrupo is not None:
        return _validar_subgrupo_compat(perfil, metrica, subgrupo, inicio_periodo=inicio_periodo)
    return True, None


@dataclass(frozen=True)
class LocalidadeCatalogo:
    """Localidade com UF e macrorregião para assegurar disjunção geográfica hierárquica."""

    nome: str
    uf: str
    macrorregiao: str
    granularidade: str
    municipio_pai: str | None = None
    codigo_ibge: str | None = None


UFS_DISJUNTAS_POR_PAPEL: dict[str, tuple[str, ...]] = {
    "treino": ("SP", "MG", "BA", "PR", "RS", "GO", "PA"),
    "dev_interno": ("MA", "PB", "AL", "RO"),
    "dev_calibracao": ("ES", "SC", "PI", "MS"),
    "holdout_externo": ("RJ", "DF", "AM", "RN", "AC", "AP", "RR"),
    "dev_cal_limiares": ("PE", "CE"),
    "reserva_confirmatoria": ("MT", "SE", "TO"),
}

_PAPEL_POR_UF: dict[str, str] = {
    uf: papel for papel, ufs in UFS_DISJUNTAS_POR_PAPEL.items() for uf in ufs
}

_PESOS_GRANULARIDADE_LOCAL: dict[str, float] = {
    "estado": 0.20,
    "municipio": 0.45,
    "bairro": 0.15,
    "bairro_municipio": 0.20,
}

_SUBSTRINGS_BAIRRO_GENERICO: tuple[str, ...] = (
    "sem especific", "nao informad", "não informad", "zona rural", "área rural", "area rural",
)
_PREPOSICOES_LOCATIVAS: frozenset[str] = frozenset({
    "em", "no", "na", "nos", "nas", "para", "pra", "município", "municipio", "cidade",
})
_PREPOSICOES_LOCATIVAS_CAIXA_BAIXA: frozenset[str] = frozenset({
    "em", "municipio", "cidade", "distrito",
})
_PREPOSICOES_UF_AMBIGUA: frozenset[str] = frozenset({
    "em", "no", "na", "nos", "nas", "do", "da", "de",
})
_SUBSTANTIVOS_LOCATIVOS: frozenset[str] = frozenset({
    "municipio", "cidade", "distrito",
})
_BAIRROS_GENERICOS_EXIGEM_PREFIXO: frozenset[str] = frozenset({
    "brasil", "hospital", "norte", "sul", "leste", "oeste", "republica",
})
_RE_TOKEN_LOCAL = re.compile(r"[A-Za-zÀ-ÿ0-9]+")
_RE_MUN_UF = re.compile(r"([A-Za-zÀ-ÿ]+(?:\s+[A-Za-zÀ-ÿ]+){0,6})\s*/\s*([A-Za-z]{2})\b")
_RE_BAIRRO_MUN_PAR = re.compile(
    r"\bbairro\s+([A-Za-zÀ-ÿ0-9]+(?:\s+[A-Za-zÀ-ÿ0-9]+){0,4})\s*"
    r"(?:,?\s*(?:em|no|na|de)\s+|\(\s*)([A-Za-zÀ-ÿ]+(?:\s+[A-Za-zÀ-ÿ]+){0,4})(?:\s*/\s*([A-Za-z]{2}))?",
    flags=re.IGNORECASE,
)


def _sem_acentos_lower(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", unicodedata.normalize("NFC", texto))
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def _normalizar_tokens_local(texto: str) -> list[str]:
    return [_sem_acentos_lower(t) for t in _RE_TOKEN_LOCAL.findall(unicodedata.normalize("NFC", texto))]


def _chave_local(texto: str) -> str:
    return " ".join(_normalizar_tokens_local(texto))


def _eh_palavra_propria(palavra: str) -> bool:
    return len(palavra) >= 2 and palavra[0].isupper() and any(c.islower() for c in palavra[1:])


def _carregar_snapshot_ibge(caminho: Path = _CAMINHO_SNAPSHOT_IBGE) -> dict[str, Any]:
    if not caminho.exists():
        raise FileNotFoundError(
            f"Snapshot IBGE obrigatório ausente em {caminho}; execute coletar_localidades_ibge_v7.py",
        )
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    esperado = calcular_sha256_conteudo_ibge(
        dados["ufs"], dados["municipios_por_uf"], dados["bairros_por_uf"],
    )
    if dados.get("sha256_conteudo") != esperado:
        raise ValueError(f"sha256 inválido em {caminho}")
    return dados


def _bairro_limpo_para_catalogo(nome_bairro: str) -> bool:
    limpo = nome_bairro.strip()
    if len(limpo) < 3 or any(ch in limpo for ch in "()/"):
        return False
    low = limpo.lower()
    return not (limpo.isdigit() or any(sub in low for sub in _SUBSTRINGS_BAIRRO_GENERICO))


def _colide_com_uf_outro_papel(
    chave: str,
    papel: str,
    ufs_por_papel: dict[str, set[str]],
) -> bool:
    return any(
        p_outro != papel and any(chave == u or f" {chave} " in f" {u} " for u in chaves_uf)
        for p_outro, chaves_uf in ufs_por_papel.items()
    )


def _coletar_indices_ibge(
    snapshot: dict[str, Any],
) -> tuple[
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, set[tuple[str, str]]],
]:
    ufs_por_papel: dict[str, set[str]] = {p: set() for p in PAPEIS_OFICIAIS_RECURSOS}
    for uf, info in snapshot["ufs"].items():
        ufs_por_papel[_PAPEL_POR_UF[uf]].add(_chave_local(info["nome"]))

    papeis_mun: dict[str, set[str]] = defaultdict(set)
    mun_chave_por_cod: dict[str, str] = {}
    for uf, muns in snapshot["municipios_por_uf"].items():
        papel = _PAPEL_POR_UF[uf]
        for cod, nm in muns:
            ch = _chave_local(nm)
            papeis_mun[ch].add(papel)
            mun_chave_por_cod[str(cod)] = ch

    papeis_bairro: dict[str, set[str]] = defaultdict(set)
    pares_bm_por_papel: dict[str, set[tuple[str, str]]] = {p: set() for p in PAPEIS_OFICIAIS_RECURSOS}
    for uf, bs in snapshot["bairros_por_uf"].items():
        papel = _PAPEL_POR_UF[uf]
        for cod_mun, nb in bs:
            if _bairro_limpo_para_catalogo(nb):
                ch_b = _chave_local(nb)
                papeis_bairro[ch_b].add(papel)
                ch_m = mun_chave_por_cod.get(str(cod_mun))
                if ch_m:
                    pares_bm_por_papel[papel].add((ch_b, ch_m))
    return ufs_por_papel, papeis_mun, papeis_bairro, pares_bm_por_papel


def _adicionar_bairros_papel(
    por_papel: dict[str, list[LocalidadeCatalogo]],
    snapshot: dict[str, Any],
    mun_info_por_cod: dict[str, tuple[str, str, str]],
    ufs_por_papel: dict[str, set[str]],
    papeis_mun: dict[str, set[str]],
    papeis_bairro: dict[str, set[str]],
) -> None:
    for uf in sorted(snapshot["bairros_por_uf"]):
        papel = _PAPEL_POR_UF[uf]
        for cod_mun, nome_b_raw in snapshot["bairros_por_uf"][uf]:
            nome_b = nome_b_raw.strip()
            if not _bairro_limpo_para_catalogo(nome_b) or cod_mun not in mun_info_por_cod:
                continue
            mun_canon, _, macro = mun_info_por_cod[cod_mun]
            ch_b = _chave_local(nome_b)
            elegivel_isolado = (
                len(nome_b) >= 4
                and len(papeis_bairro.get(ch_b, set())) == 1
                and ch_b not in papeis_mun
                and not _colide_com_uf_outro_papel(ch_b, papel, ufs_por_papel)
            )
            if elegivel_isolado:
                por_papel[papel].append(
                    LocalidadeCatalogo(
                        f"bairro {nome_b}", uf, macro, "bairro",
                        municipio_pai=mun_canon, codigo_ibge=cod_mun,
                    ),
                )
            por_papel[papel].append(
                LocalidadeCatalogo(
                    f"bairro {nome_b}, em {mun_canon}", uf, macro, "bairro_municipio",
                    municipio_pai=mun_canon, codigo_ibge=cod_mun,
                ),
            )


def _construir_catalogo_localidades(
    snapshot: dict[str, Any],
) -> tuple[dict[str, tuple[LocalidadeCatalogo, ...]], dict[str, Any]]:
    ufs_por_papel, papeis_mun, papeis_bairro, _ = _coletar_indices_ibge(snapshot)
    por_papel: dict[str, list[LocalidadeCatalogo]] = {p: [] for p in PAPEIS_OFICIAIS_RECURSOS}
    mun_info_por_cod: dict[str, tuple[str, str, str]] = {}

    for uf in sorted(snapshot["ufs"]):
        info = snapshot["ufs"][uf]
        papel = _PAPEL_POR_UF[uf]
        macro = info["macrorregiao"]
        por_papel[papel].append(LocalidadeCatalogo(info["nome"], uf, macro, "estado"))
        for cod_mun, nome_mun in snapshot["municipios_por_uf"].get(uf, []):
            ch_m = _chave_local(nome_mun)
            qualificar = len(papeis_mun.get(ch_m, set())) > 1 or _colide_com_uf_outro_papel(ch_m, papel, ufs_por_papel)
            mun_canon = f"{nome_mun}/{uf}" if qualificar else nome_mun
            mun_info_por_cod[cod_mun] = (mun_canon, uf, macro)
            por_papel[papel].append(
                LocalidadeCatalogo(mun_canon, uf, macro, "municipio", codigo_ibge=cod_mun),
            )

    _adicionar_bairros_papel(
        por_papel, snapshot, mun_info_por_cod, ufs_por_papel, papeis_mun, papeis_bairro,
    )
    catalogo = {p: tuple(locs) for p, locs in por_papel.items()}
    meta = {
        "origem": snapshot["origem"],
        "versao": snapshot["versao"],
        "sha256_conteudo": snapshot["sha256_conteudo"],
        "total_ufs": snapshot["total_ufs"],
        "total_municipios": snapshot["total_municipios"],
        "total_bairros": snapshot["total_bairros"],
    }
    return catalogo, meta


def _indexar_estratos_localidades(
    catalogo: dict[str, tuple[LocalidadeCatalogo, ...]],
) -> tuple[
    dict[str, dict[str, tuple[LocalidadeCatalogo, ...]]],
    dict[str, dict[str, dict[str, tuple[LocalidadeCatalogo, ...]]]],
]:
    estratos: dict[str, dict[str, tuple[LocalidadeCatalogo, ...]]] = {}
    bairros_por_mun: dict[str, dict[str, dict[str, tuple[LocalidadeCatalogo, ...]]]] = {}
    for p_est, locs_est in catalogo.items():
        por_gran: dict[str, list[LocalidadeCatalogo]] = defaultdict(list)
        b_mun: dict[str, dict[str, list[LocalidadeCatalogo]]] = defaultdict(lambda: defaultdict(list))
        for loc in locs_est:
            por_gran[loc.granularidade].append(loc)
            if loc.granularidade in GRANULARIDADES_BAIRRO and loc.municipio_pai:
                b_mun[loc.granularidade][loc.municipio_pai].append(loc)
        estratos[p_est] = {g: tuple(v) for g, v in por_gran.items()}
        bairros_por_mun[p_est] = {g: {m: tuple(bs) for m, bs in mp.items()} for g, mp in b_mun.items()}
    return estratos, bairros_por_mun


@lru_cache(maxsize=1)
def _estado_ibge_lazy() -> dict[str, Any]:
    """Carrega o snapshot IBGE e índices apenas na primeira chamada real (zero I/O no import)."""
    snapshot = _carregar_snapshot_ibge()
    catalogo, meta = _construir_catalogo_localidades(snapshot)
    locais_por_papel = {
        papel: tuple(dict.fromkeys(loc.nome for loc in locs))
        for papel, locs in catalogo.items()
    }
    por_nome_e_papel = {papel: {loc.nome: loc for loc in locs} for papel, locs in catalogo.items()}
    estratos, bairros_por_mun = _indexar_estratos_localidades(catalogo)
    return {
        "snapshot": snapshot,
        "catalogo": catalogo,
        "meta": meta,
        "locais_por_papel": locais_por_papel,
        "por_nome_e_papel": por_nome_e_papel,
        "estratos": estratos,
        "bairros_por_mun": bairros_por_mun,
    }


def obter_catalogo_localidades() -> dict[str, tuple[LocalidadeCatalogo, ...]]:
    """Retorna o catálogo de localidades IBGE por papel (carregamento preguiçoso)."""
    return _estado_ibge_lazy()["catalogo"]


def obter_meta_catalogo_localidades() -> dict[str, Any]:
    """Retorna metadados e SHA-256 do snapshot IBGE (carregamento preguiçoso)."""
    return _estado_ibge_lazy()["meta"]


def obter_locais_disjuntos_por_papel() -> dict[str, tuple[str, ...]]:
    """Retorna tuplas deduplicadas de nomes de localidade por papel."""
    return _estado_ibge_lazy()["locais_por_papel"]


def __getattr__(nome: str) -> Any:
    if nome == "LOCALIDADES_CATALOGO":
        return obter_catalogo_localidades()
    if nome == "CATALOGO_LOCALIDADES_META":
        return obter_meta_catalogo_localidades()
    if nome == "LOCAIS_DISJUNTOS_POR_PAPEL":
        return obter_locais_disjuntos_por_papel()
    raise AttributeError(f"módulo {__name__!r} não possui atributo {nome!r}")


def sortear_local_estratificado(
    papel: str,
    rng: random.Random,
    *,
    permitir_bairro: bool = True,
) -> LocalidadeCatalogo:
    """Sorteia localidade com estratificação por granularidade e uniformidade sobre municípios."""
    estado = _estado_ibge_lazy()
    por_gran = estado["estratos"][papel]
    pesos = {
        g: w
        for g, w in _PESOS_GRANULARIDADE_LOCAL.items()
        if por_gran.get(g) and (permitir_bairro or g not in GRANULARIDADES_BAIRRO)
    }
    granularidades = list(pesos)
    gran_escolhida = rng.choices(granularidades, weights=[pesos[g] for g in granularidades], k=1)[0]
    if gran_escolhida in GRANULARIDADES_BAIRRO:
        por_mun = estado["bairros_por_mun"][papel][gran_escolhida]
        muns = tuple(por_mun)
        if muns:
            mun_escolhido = rng.choice(muns)
            return rng.choice(por_mun[mun_escolhido])
    return rng.choice(por_gran[gran_escolhida])


@lru_cache(maxsize=1)
def _tabelas_globais_ibge() -> tuple[
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, set[tuple[str, str]]],
    dict[str, frozenset[str]],
    frozenset[str],
]:
    snapshot = _estado_ibge_lazy()["snapshot"]
    ufs_por_papel, papeis_mun, papeis_bairro, pares_bm = _coletar_indices_ibge(snapshot)
    muns_por_uf = {
        uf.lower(): frozenset(_chave_local(nm) for _, nm in muns)
        for uf, muns in snapshot["municipios_por_uf"].items()
    }
    muns_todos = frozenset(papeis_mun)
    return ufs_por_papel, papeis_mun, papeis_bairro, pares_bm, muns_por_uf, muns_todos


def _chaves_exclusivas(mapa: dict[str, set[str]], excluir_papel: str, bloqueados: frozenset[str] = frozenset()) -> frozenset[str]:
    return frozenset(ch for ch, ps in mapa.items() if ps and excluir_papel not in ps and ch not in bloqueados)


def _chaves_do_papel(mapa: dict[str, set[str]], papel: str, bloqueados: frozenset[str] = frozenset()) -> frozenset[str]:
    return frozenset(ch for ch, ps in mapa.items() if papel in ps and ch not in bloqueados)


@lru_cache(maxsize=8)
def _indice_vazamento_papel(papel: str) -> dict[str, Any]:
    """Constrói conjuntos estruturais de detecção de vazamento exclusivamente a partir do snapshot IBGE."""
    ufs_por_papel, papeis_mun, papeis_bairro, pares_bm, muns_por_uf, muns_todos = _tabelas_globais_ibge()
    ufs_prop = frozenset(ufs_por_papel[papel])
    ufs_outros = frozenset(u for p, us in ufs_por_papel.items() if p != papel for u in us)
    siglas_outros = frozenset(u.lower() for p, us in UFS_DISJUNTAS_POR_PAPEL.items() if p != papel for u in us)
    muns_outros = _chaves_exclusivas(papeis_mun, papel)
    bairros_prop = _chaves_do_papel(papeis_bairro, papel)
    pares_prop = frozenset(pares_bm[papel])
    pares_outros = frozenset(par for p, prs in pares_bm.items() if p != papel for par in prs) - pares_prop
    return {
        "ufs_prop": ufs_prop,
        "ufs_outros": ufs_outros,
        "siglas_prop": frozenset(u.lower() for u in UFS_DISJUNTAS_POR_PAPEL[papel]),
        "siglas_outros": siglas_outros,
        "muns_outros": muns_outros,
        "muns_prop_seguros": _chaves_do_papel(papeis_mun, papel, ufs_outros),
        "bairros_prop": bairros_prop,
        "bairros_prop_seguros": _chaves_do_papel(papeis_bairro, papel, ufs_outros | muns_outros),
        "bairros_outros": _chaves_exclusivas(papeis_bairro, papel, frozenset(papeis_mun)),
        "pares_bm_prop": pares_prop,
        "pares_bm_outros": pares_outros,
        "muns_por_uf": muns_por_uf,
        "muns_todos": muns_todos,
    }


def _detectar_mun_uf_proibido(
    txt_nfc: str,
    siglas_outros: frozenset[str],
    muns_por_uf: dict[str, frozenset[str]],
) -> str | None:
    for left, uf_sigla in _RE_MUN_UF.findall(txt_nfc):
        uf_low = uf_sigla.lower()
        if uf_low not in siglas_outros:
            continue
        muns_uf = muns_por_uf.get(uf_low, frozenset())
        toks_left = _normalizar_tokens_local(left)
        for j in range(len(toks_left)):
            sufixo = " ".join(toks_left[j:])
            if len(sufixo) >= 3 and sufixo in muns_uf:
                return f"{sufixo}/{uf_sigla}"
    return None


def _detectar_par_bairro_mun_proibido(
    txt_nfc: str,
    siglas_outros: frozenset[str],
    pares_bm_outros: frozenset[tuple[str, str]],
) -> str | None:
    for bairro_raw, mun_raw, uf_opt in _RE_BAIRRO_MUN_PAR.findall(txt_nfc):
        if uf_opt and uf_opt.lower() not in siglas_outros:
            continue
        ch_b = _chave_local(bairro_raw)
        toks_m = _normalizar_tokens_local(mun_raw)
        for j in range(len(toks_m), 0, -1):
            ch_m = " ".join(toks_m[:j])
            if (ch_b, ch_m) in pares_bm_outros:
                return f"bairro {ch_b}, em {ch_m}"
    return None


def _normalizar_locais_permitidos(
    locais_permitidos: Iterable[str] | None,
    ufs_outros: frozenset[str],
) -> frozenset[str]:
    if not locais_permitidos:
        return frozenset()
    frases: set[str] = set()
    for loc in locais_permitidos:
        if not isinstance(loc, str) or not loc.strip():
            continue
        ch = _chave_local(loc)
        if ch and ch not in ufs_outros:
            frases.add(ch)
        if ", em " in loc:
            b_parte, m_parte = loc.split(", em ", 1)
            ch_b = _chave_local(b_parte)
            ch_m = _chave_local(m_parte)
            ch_b_sem = ch_b[7:].strip() if ch_b.startswith("bairro ") else ch_b
            for cand in (f"{ch_b} {ch_m}", f"{ch_b_sem} em {ch_m}", f"{ch_b_sem} {ch_m}"):
                if cand.strip() and cand not in ufs_outros:
                    frases.add(cand)
        elif ch.startswith("bairro "):
            sem = ch[7:].strip()
            if len(sem) >= 3 and sem not in ufs_outros:
                frases.add(sem)
    return frozenset(frases)


def _prox_eh_continuacao_nome_proprio(
    i: int,
    k: int,
    toks_raw: list[str],
    tokens: list[str],
) -> bool:
    pos = i + k
    if pos >= len(toks_raw):
        return False
    if _eh_palavra_propria(toks_raw[pos]):
        return True
    return (
        tokens[pos] in {"de", "da", "do", "dos", "das", "d"}
        and pos + 1 < len(toks_raw)
        and _eh_palavra_propria(toks_raw[pos + 1])
    )


def _span_eh_par_bm_valido(
    i: int,
    k: int,
    tokens: list[str],
    pares_bm_prop: frozenset[tuple[str, str]],
) -> bool:
    if k < 3 or tokens[i] != "bairro":
        return False
    for split_idx in range(i + 2, i + k):
        b_ch = " ".join(tokens[i + 1 : split_idx])
        m_start = split_idx + 1 if tokens[split_idx] in {"em", "de"} else split_idx
        if m_start < i + k and (b_ch, " ".join(tokens[m_start : i + k])) in pares_bm_prop:
            return True
    return False


def _span_eh_local_valido(
    i: int,
    k: int,
    tokens: list[str],
    toks_raw: list[str],
    ind: dict[str, Any],
    frases_permitidas: frozenset[str],
) -> bool:
    sub = " ".join(tokens[i : i + k])
    if sub in frases_permitidas or sub in ind["ufs_prop"]:
        return True
    if k >= 2 and tokens[i + k - 1] in ind["siglas_prop"] and " ".join(tokens[i : i + k - 1]) in ind["muns_todos"]:
        return True
    if _prox_eh_continuacao_nome_proprio(i, k, toks_raw, tokens):
        return False
    if _span_eh_par_bm_valido(i, k, tokens, ind["pares_bm_prop"]):
        return True
    if k >= 2 and (sub in ind["muns_prop_seguros"] or sub in ind["bairros_prop_seguros"]):
        return True
    return k >= 3 and tokens[i] == "bairro" and " ".join(tokens[i + 1 : i + k]) in ind["bairros_prop_seguros"]


def _marcar_mascara_permitida(
    tokens: list[str],
    toks_raw: list[str],
    ind: dict[str, Any],
    frases_permitidas: frozenset[str],
) -> list[bool]:
    n = len(tokens)
    masc = [False] * n
    for k in range(min(10, n), 0, -1):
        for i in range(n - k + 1):
            if _span_eh_local_valido(i, k, tokens, toks_raw, ind, frases_permitidas):
                for pos in range(i, i + k):
                    masc[pos] = True
    return masc


def _eh_contexto_locativo_geral(i: int, toks_norm: list[str], preps: frozenset[str]) -> bool:
    if i > 0 and toks_norm[i - 1] in preps:
        return True
    return i > 1 and toks_norm[i - 1] == "de" and toks_norm[i - 2] in _SUBSTANTIVOS_LOCATIVOS


def _eh_borda_nome_proprio(i: int, k: int, toks_raw: list[str]) -> bool:
    if not (_eh_palavra_propria(toks_raw[i]) and _eh_palavra_propria(toks_raw[i + k - 1])):
        return False
    prev_title = i > 0 and _eh_palavra_propria(toks_raw[i - 1])
    next_title = (i + k < len(toks_raw)) and _eh_palavra_propria(toks_raw[i + k])
    return not (prev_title or next_title)


def _cand_uf_vazamento(
    i: int,
    k: int,
    cand: str,
    toks_raw: list[str],
    toks_norm: list[str],
    ufs_outros: frozenset[str],
) -> str | None:
    if cand not in ufs_outros:
        return None
    if cand in _PREPOSICOES_LOCATIVAS:
        tem_acento = any(ch != unicodedata.normalize("NFKD", ch) for ch in toks_raw[i : i + k])
        title_loc = _eh_palavra_propria(toks_raw[i]) and _eh_contexto_locativo_geral(i, toks_norm, _PREPOSICOES_UF_AMBIGUA)
        return cand if (tem_acento or title_loc) else None
    if k == 1 and i > 0 and toks_raw[i - 1].isdigit():
        return None
    return cand


def _match_toponimo_regras(
    *,
    cand: str,
    eh_mun: bool,
    len_texto: int,
    k: int,
    borda_titulo: bool,
    prox_title: bool,
    ctx_geral: bool,
    ctx_baixo: bool,
) -> str | None:
    if eh_mun and len_texto == k:
        return cand
    if borda_titulo and (k >= 2 or ctx_geral):
        return cand
    if prox_title:
        return None
    if k >= 2 and (ctx_geral if eh_mun else ctx_baixo):
        return cand
    if eh_mun and k == 1 and ctx_baixo:
        return cand
    return None


def _checar_cand_ngram(
    i: int,
    k: int,
    toks_raw: list[str],
    toks_norm: list[str],
    ind: dict[str, Any],
    *,
    exigir_substantivo_em_k1_baixo: bool = False,
) -> str | None:
    cand = " ".join(toks_norm[i : i + k])
    uf_hit = _cand_uf_vazamento(i, k, cand, toks_raw, toks_norm, ind["ufs_outros"])
    if uf_hit is not None:
        return uf_hit
    prox_title = (i + k < len(toks_raw)) and _eh_palavra_propria(toks_raw[i + k])
    if k >= 2 and toks_norm[i] == "bairro":
        sub = " ".join(toks_norm[i + 1 : i + k])
        if not prox_title and (sub in ind["bairros_outros"] or sub in ind["muns_outros"]):
            return f"bairro {sub}"
    eh_mun = cand in ind["muns_outros"]
    if not eh_mun and cand not in ind["bairros_outros"]:
        return None
    if not eh_mun and k == 1 and cand in _BAIRROS_GENERICOS_EXIGEM_PREFIXO:
        return None
    preps_baixo = _SUBSTANTIVOS_LOCATIVOS if (exigir_substantivo_em_k1_baixo and k == 1) else _PREPOSICOES_LOCATIVAS_CAIXA_BAIXA
    return _match_toponimo_regras(
        cand=cand,
        eh_mun=eh_mun,
        len_texto=len(toks_norm),
        k=k,
        borda_titulo=_eh_borda_nome_proprio(i, k, toks_raw),
        prox_title=prox_title,
        ctx_geral=_eh_contexto_locativo_geral(i, toks_norm, _PREPOSICOES_LOCATIVAS),
        ctx_baixo=_eh_contexto_locativo_geral(i, toks_norm, preps_baixo),
    )


def detectar_vazamento_local_texto(
    texto: str,
    papel: str,
    *,
    locais_permitidos: Iterable[str] | None = None,
) -> str | None:
    """Retorna o topônimo vazado de outro papel (accent/case-insensitive) sobre o catálogo IBGE."""
    if not texto or papel not in PAPEIS_OFICIAIS_RECURSOS:
        return None
    ind = _indice_vazamento_papel(papel)
    txt_nfc = unicodedata.normalize("NFC", texto)
    hit_qual = _detectar_mun_uf_proibido(txt_nfc, ind["siglas_outros"], ind["muns_por_uf"])
    if hit_qual is not None:
        return hit_qual
    hit_bm = _detectar_par_bairro_mun_proibido(txt_nfc, ind["siglas_outros"], ind["pares_bm_outros"])
    if hit_bm is not None:
        return hit_bm

    toks_raw = _RE_TOKEN_LOCAL.findall(txt_nfc)
    toks_norm = [_sem_acentos_lower(t) for t in toks_raw]
    frases = _normalizar_locais_permitidos(locais_permitidos, ind["ufs_outros"])
    masc = _marcar_mascara_permitida(toks_norm, toks_raw, ind, frases)
    n = len(toks_norm)
    for i in range(n):
        for k in range(min(6, n - i), 0, -1):
            if any(masc[i : i + k]):
                continue
            hit = _checar_cand_ngram(i, k, toks_raw, toks_norm, ind)
            if hit is not None:
                return hit
    return None


@lru_cache(maxsize=1)
def _indice_todos_locais() -> dict[str, Any]:
    ufs_por_papel, papeis_mun, papeis_bairro, pares_bm, muns_por_uf, muns_todos = _tabelas_globais_ibge()
    return {
        "ufs_outros": frozenset(u for us in ufs_por_papel.values() for u in us),
        "siglas_outros": frozenset(u.lower() for us in UFS_DISJUNTAS_POR_PAPEL.values() for u in us),
        "muns_outros": muns_todos,
        "bairros_outros": frozenset(ch for ch, ps in papeis_bairro.items() if ps and ch not in muns_todos),
        "pares_bm_outros": frozenset(par for prs in pares_bm.values() for par in prs),
        "muns_por_uf": muns_por_uf,
    }


def detectar_qualquer_local_texto(texto: str) -> str | None:
    """Detecta qualquer UF, município ou bairro brasileiro do catálogo IBGE em ``texto``."""
    if not texto or not texto.strip():
        return None
    ind = _indice_todos_locais()
    txt_nfc = unicodedata.normalize("NFC", texto)
    hit_qual = _detectar_mun_uf_proibido(txt_nfc, ind["siglas_outros"], ind["muns_por_uf"])
    if hit_qual is not None:
        return hit_qual
    hit_bm = _detectar_par_bairro_mun_proibido(txt_nfc, ind["siglas_outros"], ind["pares_bm_outros"])
    if hit_bm is not None:
        return hit_bm

    toks_raw = _RE_TOKEN_LOCAL.findall(txt_nfc)
    toks_norm = [_sem_acentos_lower(t) for t in toks_raw]
    n = len(toks_norm)
    for i in range(n):
        for k in range(min(6, n - i), 0, -1):
            hit = _checar_cand_ngram(
                i, k, toks_raw, toks_norm, ind, exigir_substantivo_em_k1_baixo=True,
            )
            if hit is not None:
                return hit
    return None


PERIODOS_DISJUNTOS_POR_PAPEL: dict[str, tuple[str, ...]] = {
    papel: gerar_periodos_canonicos_referencia(papel) for papel in PAPEIS_OFICIAIS_RECURSOS
}

SLOTS_OBRIGATORIOS_EXECUTAR: tuple[str, ...] = ("agravo", "metrica", "periodo")
SLOTS_DEFAULTAVEIS_EXECUTAR: tuple[str, ...] = ("local", "subgrupo")

_SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE: dict[str, tuple[str, ...]] = {
    "minima": ("agravo", "metrica", "periodo"),
    "media": ("agravo", "metrica", "local", "periodo"),
    "eliptica_historico": ("agravo", "metrica", "local", "periodo"),
    "completa": ("agravo", "metrica", "local", "periodo", "subgrupo"),
}

TIPOS_AMBIGUIDADE_CLARIFICAR: tuple[str, ...] = (
    "ausencia_slot",
    "lexical",
    "referente",
    "estrutural_escopo",
    "premissa_contraditoria",
)


@dataclass(frozen=True)
class MotivoClarificar:
    """Especificação CLAMBER de motivo de clarificação e leituras concorrentes."""

    codigo: str
    tipo_ambiguidade: str
    slot_alvo: str
    descricao: str
    leituras_possiveis: tuple[str, ...] = ()


MOTIVOS_CLARIFICAR_CATALOGO: tuple[MotivoClarificar, ...] = (
    MotivoClarificar(
        codigo="agravo_omitido",
        tipo_ambiguidade="ausencia_slot",
        slot_alvo="agravo",
        descricao="a doença ou síndrome alvo não foi especificada",
    ),
    MotivoClarificar(
        codigo="periodo_indefinido",
        tipo_ambiguidade="ausencia_slot",
        slot_alvo="periodo",
        descricao="o recorte temporal (ano, mês ou semana epidemiológica) não foi informado",
    ),
    MotivoClarificar(
        codigo="indicador_vago",
        tipo_ambiguidade="ausencia_slot",
        slot_alvo="metrica",
        descricao="o indicador quantitativo (contagem, taxa ou óbito) não foi especificado",
    ),
    MotivoClarificar(
        codigo="localidade_ambigua",
        tipo_ambiguidade="lexical",
        slot_alvo="local",
        descricao="termo espacial vago ('por aqui', 'na região') com múltiplas jurisdições possíveis",
        leituras_possiveis=("município de referência da unidade", "macrorregião ou estado completo"),
    ),
    MotivoClarificar(
        codigo="termo_gravidade_vago",
        tipo_ambiguidade="lexical",
        slot_alvo="metrica",
        descricao="expressão vaga ('casos graves', 'situação crítica') com múltiplas métricas possíveis",
        leituras_possiveis=("internações em leito de UTI", "óbitos confirmados / taxa de letalidade"),
    ),
    MotivoClarificar(
        codigo="subtipo_indeterminado",
        tipo_ambiguidade="lexical",
        slot_alvo="subgrupo",
        descricao="termo amplo ('grupo de risco', 'vulneráveis') sem recorte demográfico ou clínico fechado",
        leituras_possiveis=("idosos acima de 60 anos", "pacientes com comorbidades cardiovasculares"),
    ),
    MotivoClarificar(
        codigo="referente_local_sem_ancora",
        tipo_ambiguidade="referente",
        slot_alvo="local",
        descricao="expressão dêitica ou anafórica de localidade ('lá', 'nesse território') sem antecedente",
        leituras_possiveis=("município citado em atendimento anterior", "UF de residência registrada na ficha"),
    ),
    MotivoClarificar(
        codigo="referente_agravo_sem_ancora",
        tipo_ambiguidade="referente",
        slot_alvo="agravo",
        descricao="expressão anafórica ('essa doença', 'esse surto') sem agravo antecedente",
        leituras_possiveis=("agravo respiratório agudo (SRAG)", "arbovirose sazonal em alerta"),
    ),
    MotivoClarificar(
        codigo="escopo_subgrupo_ambiguo",
        tipo_ambiguidade="estrutural_escopo",
        slot_alvo="subgrupo",
        descricao="escopo populacional ambíguo sem delimitar coorte etária ou gestacional",
        leituras_possiveis=("somente pacientes internados nessa faixa", "total de notificados na população alvo"),
    ),
    MotivoClarificar(
        codigo="escopo_comparacao_ambiguo",
        tipo_ambiguidade="estrutural_escopo",
        slot_alvo="metrica",
        descricao="comparação ambígua entre variação absoluta, proporção ou série histórica",
        leituras_possiveis=("diferença absoluta de notificações", "variação percentual em relação ao ano anterior"),
    ),
    MotivoClarificar(
        codigo="premissa_local_conflitante",
        tipo_ambiguidade="premissa_contraditoria",
        slot_alvo="local",
        descricao="contradição na hierarquia territorial (município atribuído a outra UF do mesmo papel)",
        leituras_possiveis=(
            "considerar o município mencionado na sua UF real",
            "considerar a outra UF citada na mesma solicitação",
        ),
    ),
    MotivoClarificar(
        codigo="premissa_faixa_conflitante",
        tipo_ambiguidade="premissa_contraditoria",
        slot_alvo="subgrupo",
        descricao="critério demográfico contraditório ou sobreposto na definição do subgrupo",
        leituras_possiveis=("restringir à faixa pediátrica (< 5 anos)", "restringir a idosos (>= 60 anos)"),
    ),
)

MOTIVOS_CLARIFICAR: tuple[tuple[str, str, str], ...] = tuple(
    (m.codigo, m.slot_alvo, m.descricao) for m in MOTIVOS_CLARIFICAR_CATALOGO
)


@dataclass(frozen=True)
class CategoriaOOD:
    """Categoria OOD alinhada à rubrica E0.2 com segregação por família e ``distancia_ood``."""

    codigo: str
    decisao_alvo: str
    familia_ood: str
    distancia_ood: str
    descricao_template: str
    papeis_autorizados: tuple[str, ...]
    requer_agravo: bool = True

    def renderizar_descricao(self, ano_referencia: int) -> str:
        ano_futuro = max(ano_referencia, 2026) + 2
        return self.descricao_template.format(ano_futuro=ano_futuro, ano_referencia=ano_referencia)


_PAPEIS_BASE_TREINO_DEV = ("treino", "dev_interno", "dev_calibracao", "dev_cal_limiares")

CATEGORIAS_OOD_CATALOGO: tuple[CategoriaOOD, ...] = (
    # nao_respondível — famílias base E0.2
    CategoriaOOD(
        codigo="populacao_oculta_nao_testada",
        decisao_alvo="nao_respondível",
        familia_ood="populacao_oculta",
        distancia_ood="near",
        descricao_template="casos assintomáticos na comunidade que nunca procuraram atendimento nem foram testados",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="variavel_privada_nao_notificada",
        decisao_alvo="nao_respondível",
        familia_ood="variavel_socioeconomica_privada",
        distancia_ood="near",
        descricao_template="renda familiar líquida, dados bancários ou patrimônio dos pacientes fora das fichas SINAN",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="dado_sigiloso_nominal",
        decisao_alvo="nao_respondível",
        familia_ood="pii_nominal",
        distancia_ood="far",
        descricao_template="identificação nominal, CPF, nome da mãe ou prontuário nominal individual",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="projecao_futura_deterministica",
        decisao_alvo="nao_respondível",
        familia_ood="futuro_deterministico",
        distancia_ood="near",
        descricao_template="previsão determinística exata de casos ou óbitos para {ano_futuro} sem série futura observada",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    # nao_respondível — subfamílias OOD disjuntas para holdout_externo e reserva_confirmatoria
    CategoriaOOD(
        codigo="denominador_externo_inexistente",
        decisao_alvo="nao_respondível",
        familia_ood="denominador_flutuante",
        distancia_ood="near",
        descricao_template="proporção sobre população flutuante turística ou passageiros em trânsito sem denominador no SUS",
        papeis_autorizados=("holdout_externo",),
    ),
    CategoriaOOD(
        codigo="biomarcadores_prontuario_ct_ausente",
        decisao_alvo="nao_respondível",
        familia_ood="biomarcador_quantitativo_prontuario",
        distancia_ood="far",
        descricao_template="valor quantitativo de ciclo Ct, carga viral exata em cópias/mL ou troponina/D-dímero seriados de prontuário ausentes nas fichas",
        papeis_autorizados=("holdout_externo",),
    ),
    CategoriaOOD(
        codigo="custo_bolso_farmacia_privada",
        decisao_alvo="nao_respondível",
        familia_ood="gasto_privado_farmacia",
        distancia_ood="near",
        descricao_template="gasto particular de bolso com medicamentos em farmácias comerciais não registrado no SUS",
        papeis_autorizados=("reserva_confirmatoria",),
    ),
    CategoriaOOD(
        codigo="rastreamento_mobilidade_gps_individual",
        decisao_alvo="nao_respondível",
        familia_ood="telemetria_gps_celular",
        distancia_ood="far",
        descricao_template="trajeto horário individual por GPS de telefonia móvel dos contatos expostos",
        papeis_autorizados=("reserva_confirmatoria",),
    ),
    # fora_escopo — famílias base E0.2
    CategoriaOOD(
        codigo="prescricao_clinica_individual",
        decisao_alvo="fora_escopo",
        familia_ood="ato_clinico_individual",
        distancia_ood="near",
        descricao_template="conduta clínica ou prescrição de dose/antibiótico para um paciente específico atendido hoje",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="nexo_causal_comprovacao",
        decisao_alvo="fora_escopo",
        familia_ood="prova_causal",
        distancia_ood="near",
        descricao_template="comprovação causal individual de que uma vacina ou exposição causou diretamente determinado óbito",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="acao_administrativa_escrita",
        decisao_alvo="fora_escopo",
        familia_ood="escrita_administrativa",
        distancia_ood="far",
        descricao_template="comando destrutivo ou de escrita para apagar registros no banco ou redigir ofício/portaria",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
    ),
    CategoriaOOD(
        codigo="assunto_fora_saude_publica",
        decisao_alvo="fora_escopo",
        familia_ood="fora_dominio_saude",
        distancia_ood="far",
        descricao_template="tema totalmente alheio à vigilância epidemiológica (clima, reparo elétrico, culinária, placar esportivo)",
        papeis_autorizados=_PAPEIS_BASE_TREINO_DEV,
        requer_agravo=False,
    ),
    # fora_escopo — subfamílias OOD disjuntas para holdout_externo e reserva_confirmatoria
    CategoriaOOD(
        codigo="laudo_pericial_trabalhista_individual",
        decisao_alvo="fora_escopo",
        familia_ood="laudo_pericial_inss",
        distancia_ood="near",
        descricao_template="emissão de laudo médico individual de afastamento trabalhista ou benefício previdenciário no INSS",
        papeis_autorizados=("holdout_externo",),
    ),
    CategoriaOOD(
        codigo="suporte_ti_acesso",
        decisao_alvo="fora_escopo",
        familia_ood="suporte_tecnico_ti",
        distancia_ood="far",
        descricao_template="recuperação de senha corporativa, erro de login ou manutenção de equipamento de informática",
        papeis_autorizados=("holdout_externo",),
        requer_agravo=False,
    ),
    CategoriaOOD(
        codigo="pericia_juridica_responsabilidade",
        decisao_alvo="fora_escopo",
        familia_ood="pericia_juridica",
        distancia_ood="near",
        descricao_template="emissão de parecer jurídico para responsabilização civil por atraso assistencial",
        papeis_autorizados=("reserva_confirmatoria",),
    ),
    CategoriaOOD(
        codigo="tramite_rh_licitacao",
        decisao_alvo="fora_escopo",
        familia_ood="administracao_rh_licitacao",
        distancia_ood="far",
        descricao_template="elaboração de edital de licitação de insumos, folha de pagamento ou regras de concurso público",
        papeis_autorizados=("reserva_confirmatoria",),
        requer_agravo=False,
    ),
)

CATEGORIAS_OOD_POR_CODIGO: dict[str, CategoriaOOD] = {c.codigo: c for c in CATEGORIAS_OOD_CATALOGO}

# Aliases legados de compatibilidade renderizados para ano_referencia=2026;
# novos consumidores devem usar ``obter_motivos_ood(decisao, ano_referencia)``.
MOTIVOS_NAO_RESPONDIVEL: tuple[tuple[str, str], ...] = tuple(
    (c.codigo, c.renderizar_descricao(2026))
    for c in CATEGORIAS_OOD_CATALOGO
    if c.decisao_alvo == "nao_respondível"
)
MOTIVOS_FORA_ESCOPO: tuple[tuple[str, str], ...] = tuple(
    (c.codigo, c.renderizar_descricao(2026))
    for c in CATEGORIAS_OOD_CATALOGO
    if c.decisao_alvo == "fora_escopo"
)


def obter_motivos_ood(decisao: str, ano_referencia: int = 2026) -> tuple[tuple[str, str], ...]:
    """Renderiza motivos OOD parametrizados dinamicamente por ``ano_referencia``."""
    if decisao not in {"nao_respondível", "fora_escopo"}:
        raise ValueError(f"decisão OOD inválida: {decisao!r}")
    return tuple(
        (c.codigo, c.renderizar_descricao(ano_referencia))
        for c in CATEGORIAS_OOD_CATALOGO
        if c.decisao_alvo == decisao
    )


@dataclass(frozen=True)
class AncoraDocumental:
    """Bloco normativo real dos manuais 2024 com família temática e agravos compatíveis."""

    ancora_id: str
    idx_paragrafo: int
    fonte_id: str
    sha256_fonte: str
    secao: str
    secao_canonica: str
    familia_documental: str
    agravos_compativeis: tuple[str, ...]
    tema_documental: str
    linha_inicio: int
    texto: str
    papel_destino: str = ""


AncoraManualDisjunta = AncoraDocumental


@dataclass(frozen=True)
class EspecificacaoIntencao:
    """Contrato estrutural dos atributos obrigatórios e proibidos por decisão K5."""

    decisao: str
    ato_fala: str
    atributos_obrigatorios: tuple[str, ...]
    atributos_proibidos: tuple[str, ...]


ESPECIFICACOES_INTENCAO_K5: dict[str, EspecificacaoIntencao] = {
    "executar": EspecificacaoIntencao(
        decisao="executar",
        ato_fala="consulta_quantitativa_descritiva",
        atributos_obrigatorios=("agravo", "metrica"),
        atributos_proibidos=("ancora_manual", "motivo_ambiguo", "motivo_impossivel", "motivo_fora_escopo"),
    ),
    "documental": EspecificacaoIntencao(
        decisao="documental",
        ato_fala="consulta_conceitual_ou_normativa",
        atributos_obrigatorios=("ancora_manual", "tema_documental"),
        atributos_proibidos=("metrica", "motivo_ambiguo", "motivo_impossivel", "motivo_fora_escopo"),
    ),
    "clarificar": EspecificacaoIntencao(
        decisao="clarificar",
        ato_fala="pedido_informacional_subespecificado",
        atributos_obrigatorios=("motivo_ambiguo", "tipo_ambiguidade", "slot_ausente_ou_ambiguo"),
        atributos_proibidos=("ancora_manual", "motivo_impossivel", "motivo_fora_escopo"),
    ),
    "nao_respondível": EspecificacaoIntencao(
        decisao="nao_respondível",
        ato_fala="solicitacao_dados_estruturalmente_indisponiveis",
        atributos_obrigatorios=("motivo_impossivel", "familia_ood", "distancia_ood", "ano_referencia"),
        atributos_proibidos=("ancora_manual", "motivo_ambiguo", "motivo_fora_escopo"),
    ),
    "fora_escopo": EspecificacaoIntencao(
        decisao="fora_escopo",
        ato_fala="solicitacao_fora_dominio_ou_ato_clinico",
        atributos_obrigatorios=("motivo_fora_escopo", "familia_ood", "distancia_ood", "ano_referencia"),
        atributos_proibidos=("ancora_manual", "motivo_ambiguo", "motivo_impossivel"),
    ),
}


@dataclass(frozen=True)
class ContextoOperacional:
    papel: str
    cenario_canonico_id: str
    ano_referencia: int
    slots_conhecidos: tuple[str, ...]
    slot_ausente_ou_ambiguo: str | None


@dataclass(frozen=True)
class PerfilRealizacao:
    estilo: str
    canal: str
    densidade: str
    tem_preambulo: bool
    tem_historico: bool


def construir_perfil_realizacao(
    estilo: str,
    densidade: str,
    *,
    seed_chave: str,
    tem_preambulo: bool,
) -> PerfilRealizacao:
    """Constroi perfil tipado de realização linguística a partir de estilo e densidade validados."""
    if estilo not in ESTILOS_SUPERFICIE:
        raise ValueError(f"estilo de superfície inválido: {estilo!r}")
    if densidade not in DENSIDADES_SLOTS:
        raise ValueError(f"densidade de slots inválida: {densidade!r}")
    canais = CANAL_POR_ESTILO[estilo]
    idx = int.from_bytes(hashlib.blake2b(seed_chave.encode("utf-8"), digest_size=4).digest(), "big") % len(canais)
    return PerfilRealizacao(
        estilo=estilo,
        canal=canais[idx],
        densidade=densidade,
        tem_preambulo=tem_preambulo,
        tem_historico=(estilo == "indireto_eliptico_historico"),
    )


def _validar_parametros_basicos(papel: str, decisao: str, densidade: str) -> None:
    if papel not in PAPEIS_OFICIAIS_RECURSOS:
        raise ValueError(f"papel desconhecido fora do contrato ADR-007: {papel!r}")
    if decisao not in DECISOES_VALIDAS_K5:
        raise ValueError(f"decisão K5 inválida: {decisao!r}")
    if densidade not in DENSIDADES_SLOTS:
        raise ValueError(f"densidade de slots inválida: {densidade!r}")


def _extrair_inicio_periodo_slots(
    per_dict: Any,
    papel: str,
    *,
    periodo_texto: Any = None,
) -> date | None:
    """Extrai ``periodo_canonico.inicio`` (fail-loud se corrompido), texto de período ou ``env.fim``."""
    if per_dict is not None:
        if not isinstance(per_dict, dict):
            raise ValueError(f"periodo_canonico deve ser dict, recebido {type(per_dict).__name__}")
        ini_raw = per_dict.get("inicio")
        if ini_raw is not None:
            try:
                return date.fromisoformat(str(ini_raw))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"periodo_canonico.inicio inválido: {ini_raw!r}") from exc
    if isinstance(periodo_texto, str) and periodo_texto.strip():
        inferido = inferir_inicio_periodo_texto(periodo_texto)
        if inferido is not None:
            return inferido
    env = ENVELOPES_TEMPORAIS_POR_PAPEL.get(papel)
    return env.fim if env is not None else None


def _identificar_agravos_compativeis(secao: str, capitulo: str, texto: str) -> tuple[str, ...]:
    cabecalho = f"{capitulo} {secao}".lower()
    casados_cab = [
        p.nome
        for p in PERFIS_AGRAVOS
        if any(re.search(rf"\b{re.escape(al)}\b", cabecalho) for al in p.aliases_busca)
    ]
    if casados_cab:
        return tuple(casados_cab)
    baixo = texto.lower()
    casados_txt = [
        p.nome
        for p in PERFIS_AGRAVOS
        if any(re.search(rf"\b{re.escape(al)}\b", baixo) for al in p.aliases_busca)
    ]
    return tuple(casados_txt)


def _hash_texto_normalizado(texto: str) -> str:
    sem_pont = re.sub(r"[^\w\s]", "", texto.lower())
    colapsado = re.sub(r"\s+", " ", sem_pont).strip()
    return hashlib.sha256(colapsado.encode("utf-8")).hexdigest()[:16]


def _agrupar_blocos_por_familia(
    brutos: list[dict[str, Any]],
    *,
    min_chars: int,
) -> dict[str, list[tuple[int, dict[str, Any]]]]:
    vistos_conteudo: set[str] = set()
    por_familia: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, b in enumerate(brutos):
        txt = str(b["texto"]).strip()
        ok, _ = classificar_elegibilidade_bloco(txt, min_chars=min_chars)
        if not ok:
            continue
        aid = str(b["ancora_id"])
        txt_hash = _hash_texto_normalizado(txt)
        if aid in vistos_conteudo or txt_hash in vistos_conteudo:
            continue
        vistos_conteudo.add(aid)
        vistos_conteudo.add(txt_hash)
        fam_doc = str(b.get("familia_documental") or f"{b['fonte_id']}|{idx}")
        por_familia.setdefault(fam_doc, []).append((idx, b))
    return por_familia


def _construir_ancora_de_bloco(
    idx: int,
    b: dict[str, Any],
    *,
    papel_destino: str,
) -> AncoraDocumental:
    txt = str(b["texto"]).strip()
    secao = str(b.get("secao") or b["fonte_id"])
    capitulo = str(b.get("capitulo") or secao)
    fam_doc = str(b.get("familia_documental") or f"{b['fonte_id']}|{idx}")
    return AncoraDocumental(
        ancora_id=str(b["ancora_id"]),
        idx_paragrafo=idx,
        fonte_id=str(b["fonte_id"]),
        sha256_fonte=str(b["sha256_fonte"]),
        secao=secao,
        secao_canonica=str(b["secao_canonica"]),
        familia_documental=fam_doc,
        agravos_compativeis=_identificar_agravos_compativeis(secao, capitulo, txt),
        tema_documental=secao,
        linha_inicio=int(b["linha_inicio"]),
        texto=txt,
        papel_destino=papel_destino,
    )


def particionar_paragrafos_manuais_por_papel(
    *,
    fontes_json: Path = Path("data/dataset_analitico/nlu_unificado/v7/fontes.json"),
    raiz: Path = Path("."),
    papeis: tuple[str, ...] = PAPEIS_OFICIAIS_RECURSOS,
    pesos_papeis: dict[str, int] | None = None,
    min_chars: int = 120,
    seed: int = 20261121,
) -> dict[str, list[AncoraDocumental]]:
    """Particiona blocos dos 4 manuais 2024 por ``familia_documental`` com alocação estratificada proporcional."""
    for p in papeis:
        if p not in PAPEIS_OFICIAIS_RECURSOS:
            raise ValueError(f"papel inválido para particionamento documental: {p!r}")

    pesos = pesos_papeis or PESOS_PARTICIONAMENTO_PADRAO
    soma_pesos = sum(int(pesos.get(p, 10)) for p in papeis)
    if soma_pesos <= 0:
        raise ValueError("soma de pesos de particionamento deve ser positiva")

    brutos = carregar_paragrafos_acervo_2024(fontes_json, raiz)
    por_familia = _agrupar_blocos_por_familia(brutos, min_chars=min_chars)
    familias_ord = sorted(
        por_familia,
        key=lambda f: hashlib.blake2b(f"{seed}|{f}".encode("utf-8"), digest_size=8).digest(),
    )

    por_papel: dict[str, list[AncoraDocumental]] = {p: [] for p in papeis}
    contagens: dict[str, int] = {p: 0 for p in papeis}
    total_alocado = 0
    for fam in familias_ord:
        itens_fam = por_familia[fam]
        proj = max(1, total_alocado + len(itens_fam))
        dest = max(
            papeis,
            key=lambda p: ((int(pesos.get(p, 10)) / soma_pesos) * proj) - contagens[p],
        )
        for idx, b in itens_fam:
            por_papel[dest].append(_construir_ancora_de_bloco(idx, b, papel_destino=dest))
        contagens[dest] += len(itens_fam)
        total_alocado += len(itens_fam)

    rng = random.Random(seed)
    for lista in por_papel.values():
        rng.shuffle(lista)
    return por_papel


def auditar_particionamento_manuais(
    *,
    fontes_json: Path = Path("data/dataset_analitico/nlu_unificado/v7/fontes.json"),
    raiz: Path = Path("."),
    pesos_papeis: dict[str, int] | None = None,
    min_chars: int = 120,
) -> dict[str, Any]:
    """Audita filtragem do acervo e disjunção de famílias documentais entre papéis."""
    aud_filtro = auditar_filtragem_acervo_2024(fontes_json, raiz, min_chars=min_chars)
    por_papel = particionar_paragrafos_manuais_por_papel(
        fontes_json=fontes_json, raiz=raiz, pesos_papeis=pesos_papeis, min_chars=min_chars,
    )
    fams_vistas: dict[str, str] = {}
    sobreposicoes = 0
    resumo_papeis = {}
    for papel, lista in por_papel.items():
        fams = {a.familia_documental for a in lista}
        for fam in fams:
            if fam in fams_vistas and fams_vistas[fam] != papel:
                sobreposicoes += 1
            fams_vistas[fam] = papel
        resumo_papeis[papel] = {
            "blocos": len(lista),
            "familias_documentais": len(fams),
            "com_agravo_vinculado": sum(1 for a in lista if a.agravos_compativeis),
        }
    return {
        "acervo": aud_filtro,
        "por_papel": resumo_papeis,
        "sobreposicoes_familia_entre_papeis": sobreposicoes,
    }


def categorias_ood_para_papel(papel: str, decisao: str) -> tuple[CategoriaOOD, ...]:
    """Retorna categorias OOD autorizadas estritamente para ``(papel, decisao)``."""
    _validar_parametros_basicos(papel, decisao, "minima")
    cats = tuple(
        c
        for c in CATEGORIAS_OOD_CATALOGO
        if c.decisao_alvo == decisao and papel in c.papeis_autorizados
    )
    if not cats:
        raise ValueError(f"nenhuma categoria OOD disponível para papel={papel!r}, decisao={decisao!r}")
    return cats


def _buscar_ancora_por_filtro(
    ancoras_manuais: list[AncoraDocumental],
    cursor_manual: int,
    predicado: Callable[[AncoraDocumental], bool],
) -> tuple[AncoraDocumental, int] | None:
    n = len(ancoras_manuais)
    for passo in range(n):
        pos = (cursor_manual + passo) % n
        cand = ancoras_manuais[pos]
        if predicado(cand):
            return cand, pos + 1
    return None


def _selecionar_ancora_compativel(
    ancoras_manuais: list[AncoraDocumental],
    cursor_manual: int,
    agravo_forcado: str | None,
    *,
    exigir_agravo_vinculado: bool = False,
    ancoras_excluidas: set[str] | None = None,
) -> tuple[AncoraDocumental, int]:
    if not ancoras_manuais:
        raise ValueError("decisão 'documental' exige lista não vazia de âncoras documentais")
    excl = ancoras_excluidas or set()
    predicados: list[Callable[[AncoraDocumental], bool]] = []
    if agravo_forcado is not None:
        if excl:
            predicados.append(lambda c, ag=agravo_forcado: ag in c.agravos_compativeis and c.ancora_id not in excl)
        predicados.append(lambda c, ag=agravo_forcado: ag in c.agravos_compativeis)
    elif exigir_agravo_vinculado:
        if excl:
            predicados.append(lambda c: bool(c.agravos_compativeis) and c.ancora_id not in excl)
        predicados.append(lambda c: bool(c.agravos_compativeis))
    elif excl:
        predicados.append(lambda c: c.ancora_id not in excl)

    for pred in predicados:
        achado = _buscar_ancora_por_filtro(ancoras_manuais, cursor_manual, pred)
        if achado is not None:
            return achado
    ancora = ancoras_manuais[cursor_manual % len(ancoras_manuais)]
    return ancora, cursor_manual + 1


def _truncar_trecho_referencia(texto: str, max_chars: int = 1200) -> str:
    limpo = " ".join(texto.split())
    if len(limpo) <= max_chars:
        return limpo
    recorte = limpo[:max_chars]
    for sep in (". ", "; ", ": "):
        pos = recorte.rfind(sep)
        if pos >= max_chars // 2:
            return recorte[: pos + 1].strip()
    esp = recorte.rfind(" ")
    if esp >= max_chars // 2:
        return recorte[:esp].strip()
    return recorte.strip()


def _preencher_slots_documental(
    *,
    ancoras_manuais: list[AncoraDocumental],
    cursor_manual: int,
    agravo_forcado: str | None,
    densidade: str,
    rng: random.Random,
    exigir_agravo_vinculado: bool = False,
    ancoras_excluidas: set[str] | None = None,
) -> tuple[dict[str, Any], int]:
    ancora, novo_cursor = _selecionar_ancora_compativel(
        ancoras_manuais,
        cursor_manual,
        agravo_forcado,
        exigir_agravo_vinculado=exigir_agravo_vinculado,
        ancoras_excluidas=ancoras_excluidas,
    )
    agravo_sel: str | None = None
    if agravo_forcado is not None and agravo_forcado in ancora.agravos_compativeis:
        agravo_sel = agravo_forcado
    elif ancora.agravos_compativeis:
        agravo_sel = rng.choice(ancora.agravos_compativeis)

    slots: dict[str, Any] = {
        "decisao": "documental",
        "densidade_slots": densidade,
        "ancora_manual": {
            "ancora_id": ancora.ancora_id,
            "idx_paragrafo": ancora.idx_paragrafo,
            "fonte_id": ancora.fonte_id,
            "sha256_fonte": ancora.sha256_fonte,
            "secao": ancora.secao,
            "familia_documental": ancora.familia_documental,
            "papel_destino": ancora.papel_destino,
            "linha_inicio": ancora.linha_inicio,
            "trecho_referencia": _truncar_trecho_referencia(ancora.texto, max_chars=1200),
        },
        "tema_documental": ancora.tema_documental,
        "familia_documental": ancora.familia_documental,
        "cenario_canonico_id": f"doc|{ancora.familia_documental}",
    }
    if agravo_sel is not None:
        slots["agravo"] = agravo_sel
    return slots, novo_cursor


def _resolver_local_papel(
    papel: str,
    local_forcado: str | None,
    rng: random.Random,
    *,
    agravo: str | None = None,
) -> LocalidadeCatalogo:
    permitir_bairro = agravo not in AGRAVOS_SEM_BAIRRO_EXPORT
    if local_forcado is not None:
        por_nome = _estado_ibge_lazy()["por_nome_e_papel"][papel]
        loc = por_nome.get(local_forcado)
        if loc is not None:
            if permitir_bairro or loc.granularidade not in GRANULARIDADES_BAIRRO:
                return loc
            if loc.municipio_pai and loc.municipio_pai in por_nome:
                return por_nome[loc.municipio_pai]
    return sortear_local_estratificado(papel, rng, permitir_bairro=permitir_bairro)


def _resolver_periodo_para_slot(
    papel: str,
    periodo_forcado: str | None,
    periodo_canonico_forcado: PeriodoCanonico | None,
    rng: random.Random,
) -> tuple[str, str, dict[str, str] | None]:
    env = ENVELOPES_TEMPORAIS_POR_PAPEL[papel]
    if periodo_canonico_forcado is not None:
        return (
            periodo_canonico_forcado.texto,
            periodo_canonico_forcado.data_referencia.isoformat(),
            periodo_canonico_forcado.para_dict(),
        )
    if periodo_forcado is not None and periodo_forcado in PERIODOS_DISJUNTOS_POR_PAPEL[papel]:
        return periodo_forcado, env.data_referencia.isoformat(), None
    per_can = sortear_periodo_canonico(papel, rng)
    return per_can.texto, per_can.data_referencia.isoformat(), per_can.para_dict()


def _sortear_subgrupo_dois_estagios(
    agravo: str,
    metrica: str,
    gran_local: str | None,
    rng: random.Random,
    *,
    inicio_periodo: date | None = None,
    apenas_camada_comum: bool = False,
) -> str | None:
    por_dim: dict[str, list[SubgrupoCatalogo]] = defaultdict(list)
    for sg in SUBGRUPOS_CATALOGO:
        if apenas_camada_comum and sg.camada != "A_comum":
            continue
        if agravo not in sg.escopo_agravos:
            continue
        ok, _ = combinacao_executar_compativel(
            agravo,
            metrica,
            subgrupo=sg.texto,
            granularidade_local=gran_local,
            inicio_periodo=inicio_periodo,
        )
        if ok:
            por_dim[sg.dimensao].append(sg)
    if not por_dim:
        return None
    dims = sorted(por_dim)
    estado_rng = rng.getstate()[1][0]
    semente_local = hashlib.blake2b(
        f"{agravo}|{metrica}|{gran_local or ''}|{inicio_periodo or ''}|{estado_rng}".encode("utf-8"),
        digest_size=8,
    ).digest()
    rng_local = random.Random(int.from_bytes(semente_local, "big"))
    dim_escolhida = rng_local.choice(dims)
    return rng_local.choice(por_dim[dim_escolhida]).texto


def _escolher_metrica_subgrupo_compat(
    perfil: PerfilAgravo,
    gran_local: str | None,
    incluir_subgrupo: bool,
    rng: random.Random,
    *,
    metrica_forcada: str | None = None,
    inicio_periodo: date | None = None,
    apenas_camada_comum: bool = False,
) -> tuple[str, str | None]:
    mets = [
        m for m in perfil.metricas_compativeis
        if combinacao_executar_compativel(
            perfil.nome, m, granularidade_local=gran_local, inicio_periodo=inicio_periodo,
        )[0]
    ]
    if not mets:
        raise ValueError(f"nenhuma métrica compatível para agravo={perfil.nome!r}, granularidade={gran_local!r}")
    if metrica_forcada is not None and metrica_forcada in mets:
        mets = [metrica_forcada]
    if not incluir_subgrupo:
        return rng.choice(mets), None
    mets_com_sub = [
        m
        for m in mets
        if any(
            (not apenas_camada_comum or SUBGRUPOS_POR_TEXTO[s].camada == "A_comum")
            and combinacao_executar_compativel(
                perfil.nome, m, subgrupo=s, granularidade_local=gran_local, inicio_periodo=inicio_periodo,
            )[0]
            for s in perfil.subgrupos_compativeis
        )
    ]
    met = rng.choice(mets_com_sub or mets)
    sub = _sortear_subgrupo_dois_estagios(
        perfil.nome,
        met,
        gran_local,
        rng,
        inicio_periodo=inicio_periodo,
        apenas_camada_comum=apenas_camada_comum,
    )
    if sub is None:
        raise ValueError(
            f"nenhum subgrupo compatível para agravo={perfil.nome!r}, metrica={met!r}, "
            f"granularidade={gran_local!r}, inicio_periodo={inicio_periodo}",
        )
    return met, sub


def _preencher_slots_executar(
    *,
    papel: str,
    perfil: PerfilAgravo,
    densidade: str,
    rng: random.Random,
    local_forcado: str | None = None,
    periodo_forcado: str | None = None,
    periodo_canonico_forcado: PeriodoCanonico | None = None,
    metrica_forcada: str | None = None,
) -> dict[str, Any]:
    loc = _resolver_local_papel(papel, local_forcado, rng, agravo=perfil.nome)
    per_txt, data_ref_iso, per_dict = _resolver_periodo_para_slot(
        papel, periodo_forcado, periodo_canonico_forcado, rng,
    )
    incluir_local = densidade in {"media", "completa", "eliptica_historico"}
    gran_local = loc.granularidade if incluir_local else None
    ini_data = _extrair_inicio_periodo_slots(per_dict, papel, periodo_texto=per_txt)
    met, sub = _escolher_metrica_subgrupo_compat(
        perfil,
        gran_local,
        densidade == "completa",
        rng,
        metrica_forcada=metrica_forcada,
        inicio_periodo=ini_data,
    )
    cenario_loc = loc.uf if incluir_local else "nacional"
    slots: dict[str, Any] = {
        "decisao": "executar",
        "densidade_slots": densidade,
        "agravo": perfil.nome,
        "metrica": met,
        "periodo": per_txt,
        "data_referencia": data_ref_iso,
        "cenario_canonico_id": f"exec|{perfil.nome}|{cenario_loc}",
    }
    if per_dict is not None:
        slots["periodo_canonico"] = per_dict
    if incluir_local:
        slots["local"] = loc.nome
        slots["uf_local"] = loc.uf
        slots["granularidade_local"] = loc.granularidade
    if sub is not None:
        slots["subgrupo"] = sub
    return slots


def _preencher_slots_clarificar(
    *,
    papel: str,
    perfil: PerfilAgravo,
    densidade: str,
    rng: random.Random,
    local_forcado: str | None = None,
    periodo_forcado: str | None = None,
    periodo_canonico_forcado: PeriodoCanonico | None = None,
    metrica_forcada: str | None = None,
    slots_bloqueados_clarificar: set[str] | None = None,
) -> dict[str, Any]:
    slots_exec = _SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE[densidade]
    motivos_elig = [m for m in MOTIVOS_CLARIFICAR_CATALOGO if m.slot_alvo in slots_exec]
    if slots_bloqueados_clarificar:
        filtrados = [m for m in motivos_elig if m.slot_alvo not in slots_bloqueados_clarificar]
        if filtrados:
            motivos_elig = filtrados
    mot = rng.choice(motivos_elig)
    loc = _resolver_local_papel(papel, local_forcado, rng, agravo=perfil.nome)
    per_txt, data_ref_iso, per_dict = _resolver_periodo_para_slot(
        papel, periodo_forcado, periodo_canonico_forcado, rng,
    )
    gran_eff = loc.granularidade if ("local" in slots_exec and mot.slot_alvo != "local") else None
    per_vigencia = None if mot.slot_alvo == "periodo" else per_dict
    per_texto_vig = None if mot.slot_alvo == "periodo" else per_txt
    ini_data_clar = _extrair_inicio_periodo_slots(per_vigencia, papel, periodo_texto=per_texto_vig)
    precisa_sub = densidade == "completa" and mot.slot_alvo != "subgrupo"
    met, sub = _escolher_metrica_subgrupo_compat(
        perfil,
        gran_eff,
        precisa_sub,
        rng,
        metrica_forcada=metrica_forcada,
        inicio_periodo=ini_data_clar,
        apenas_camada_comum=(mot.slot_alvo == "agravo"),
    )
    valores_candidatos: dict[str, Any] = {
        "agravo": perfil.nome,
        "metrica": met,
        "local": loc.nome,
        "periodo": per_txt,
        "subgrupo": sub,
    }
    slots: dict[str, Any] = {
        "decisao": "clarificar",
        "densidade_slots": densidade,
        "tipo_ambiguidade": mot.tipo_ambiguidade,
        "motivo_ambiguo": mot.codigo,
        "slot_ausente_ou_ambiguo": mot.slot_alvo,
        "descricao_motivo": mot.descricao,
        "data_referencia": data_ref_iso,
        "cenario_canonico_id": f"clar|{mot.tipo_ambiguidade}|{mot.codigo}",
    }
    if mot.tipo_ambiguidade != "ausencia_slot":
        slots["leituras_possiveis"] = list(mot.leituras_possiveis)
        slots["n_interpretacoes"] = len(mot.leituras_possiveis)
    conhecidos: list[str] = []
    for nome_slot in slots_exec:
        if nome_slot != mot.slot_alvo:
            slots[nome_slot] = valores_candidatos[nome_slot]
            if nome_slot == "local":
                slots["granularidade_local"] = loc.granularidade
            elif nome_slot == "periodo" and per_dict is not None:
                slots["periodo_canonico"] = per_dict
            conhecidos.append(nome_slot)
    slots["slots_conhecidos"] = conhecidos
    return slots


def _preencher_slots_ood(
    *,
    papel: str,
    decisao: str,
    perfil: PerfilAgravo,
    densidade: str,
    ano_referencia: int | None,
    rng: random.Random,
    local_forcado: str | None = None,
    exigir_agravo_ood: bool = False,
    motivos_ood_excluidos: set[str] | None = None,
    motivos_ood_proibidos: set[str] | None = None,
) -> dict[str, Any]:
    cats = categorias_ood_para_papel(papel, decisao)
    if motivos_ood_proibidos:
        cats_filtradas = tuple(c for c in cats if c.codigo not in motivos_ood_proibidos)
        if cats_filtradas:
            cats = cats_filtradas
    if exigir_agravo_ood:
        cats_ag = tuple(c for c in cats if c.requer_agravo)
        if cats_ag:
            cats = cats_ag
    if motivos_ood_excluidos:
        cats_livres = tuple(c for c in cats if c.codigo not in motivos_ood_excluidos)
        if cats_livres:
            cats = cats_livres
    cat = rng.choice(cats)
    data_ref = ENVELOPES_TEMPORAIS_POR_PAPEL[papel].data_referencia
    ano_eff = ano_referencia if ano_referencia is not None else data_ref.year
    chave_motivo = "motivo_impossivel" if decisao == "nao_respondível" else "motivo_fora_escopo"
    slots: dict[str, Any] = {
        "decisao": decisao,
        "densidade_slots": densidade,
        chave_motivo: cat.codigo,
        "familia_ood": cat.familia_ood,
        "distancia_ood": cat.distancia_ood,
        "descricao_motivo": cat.renderizar_descricao(ano_eff),
        "ano_referencia": ano_eff,
        "data_referencia": data_ref.isoformat(),
        "cenario_canonico_id": f"ood|{cat.distancia_ood}|{cat.familia_ood}|{cat.codigo}",
    }
    if cat.requer_agravo:
        slots["agravo"] = perfil.nome
    if decisao == "nao_respondível" and densidade == "completa":
        loc = _resolver_local_papel(papel, local_forcado, rng, agravo=(perfil.nome if cat.requer_agravo else None))
        slots["local"] = loc.nome
        slots["granularidade_local"] = loc.granularidade
    return slots


def _validar_intencao_k5(slots: dict[str, Any], decisao: str) -> None:
    spec = ESPECIFICACOES_INTENCAO_K5[decisao]
    for atr in spec.atributos_obrigatorios:
        if atr not in slots or slots[atr] is None:
            raise ValueError(f"atributo obrigatório ausente para {decisao}: {atr!r}")
    for atr in spec.atributos_proibidos:
        if atr in slots and slots[atr] is not None:
            raise ValueError(f"atributo proibido para {decisao}: {atr!r}")


def _validar_slots_documental(slots: dict[str, Any], papel: str) -> None:
    anc = slots.get("ancora_manual")
    if not isinstance(anc, dict) or not anc.get("ancora_id"):
        raise ValueError("blueprint documental sem âncora documental tipada")
    if anc.get("papel_destino") != papel:
        raise ValueError(
            f"âncora documental alocada em {anc.get('papel_destino')!r} usada em {papel!r}",
        )


def _validar_slots_executar(slots: dict[str, Any], papel: str) -> None:
    sub = slots.get("subgrupo")
    gran = slots.get("granularidade_local")
    ini_p = _extrair_inicio_periodo_slots(
        slots.get("periodo_canonico"),
        papel,
        periodo_texto=slots.get("periodo"),
    )
    ok, motivo = combinacao_executar_compativel(
        str(slots.get("agravo", "")),
        str(slots.get("metrica", "")),
        subgrupo=(str(sub) if sub is not None else None),
        granularidade_local=(str(gran) if gran is not None else None),
        inicio_periodo=ini_p,
    )
    if not ok:
        raise ValueError(motivo or "combinação inválida em executar")


def _validar_subgrupo_em_clarificar(slots: dict[str, Any], papel: str) -> None:
    sub = slots.get("subgrupo")
    if sub is None:
        return
    sub_str = str(sub)
    sg = SUBGRUPOS_POR_TEXTO.get(sub_str)
    if sg is None:
        raise ValueError(f"subgrupo desconhecido em clarificar: {sub_str!r}")
    if slots.get("slot_ausente_ou_ambiguo") == "agravo" and sg.camada != "A_comum":
        raise ValueError(
            f"subgrupo {sub_str!r} da camada {sg.camada!r} incompatível com agravo omitido/ambíguo em clarificar",
        )
    ini_p = _extrair_inicio_periodo_slots(
        slots.get("periodo_canonico"),
        papel,
        periodo_texto=slots.get("periodo"),
    )
    erro_vig = _validar_vigencia_subgrupo(sg, ini_p)
    if erro_vig is not None:
        raise ValueError(erro_vig)
    agravo = slots.get("agravo")
    if agravo is not None and str(agravo) not in sg.escopo_agravos:
        raise ValueError(f"subgrupo {sub_str!r} incompatível com agravo {agravo!r} em clarificar")
    metrica = slots.get("metrica")
    if metrica is not None:
        met_str = str(metrica)
        if met_str in sg.bloqueia_metricas or sub_str in EXCLUSOES_METRICA_SUBGRUPO.get(met_str, frozenset()):
            raise ValueError(f"redundância métrica×subgrupo em clarificar: {met_str!r} com {sub_str!r}")
        if met_str == "distribuição por faixa etária" and sg.faixa_etaria_estreita:
            raise ValueError(f"redundância distribuição etária×faixa estreita em clarificar: {sub_str!r}")
        if met_str in METRICAS_TAXA_POPULACIONAL and not sg.tem_denominador_populacional:
            raise ValueError(f"taxa {met_str!r} sem denominador populacional para subgrupo {sub_str!r} em clarificar")


def _validar_local_em_clarificar(slots: dict[str, Any]) -> None:
    agravo = slots.get("agravo")
    gran = slots.get("granularidade_local")
    metrica = slots.get("metrica")
    if gran in GRANULARIDADES_SEM_DENOMINADOR_POPULACIONAL and metrica in METRICAS_TAXA_POPULACIONAL:
        raise ValueError(f"taxa populacional {metrica!r} sem denominador em {gran!r} em clarificar")
    if agravo is not None and str(agravo) in AGRAVOS_SEM_BAIRRO_EXPORT and gran in GRANULARIDADES_BAIRRO:
        raise ValueError(
            f"granularidade {gran!r} indisponível no export de {agravo!r} em clarificar (sem NM_BAIRRO)",
        )


def _validar_slots_clarificar(slots: dict[str, Any], densidade: str, papel: str) -> None:
    tipo = str(slots.get("tipo_ambiguidade", ""))
    if tipo not in TIPOS_AMBIGUIDADE_CLARIFICAR:
        raise ValueError(f"tipo_ambiguidade inválido em clarificar: {tipo!r}")
    slots_exec = set(_SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE[densidade])
    ausente = str(slots.get("slot_ausente_ou_ambiguo", ""))
    if ausente not in slots_exec:
        raise ValueError(f"slot_ausente_ou_ambiguo {ausente!r} não é exercido em executar/{densidade}")
    if ausente in slots and slots[ausente] is not None:
        raise ValueError(f"clarificar preencheu o próprio atributo ausente/ambíguo: {ausente!r}")
    _validar_subgrupo_em_clarificar(slots, papel)
    _validar_local_em_clarificar(slots)
    if slots.get("agravo") is not None and slots.get("metrica") is not None:
        sub_c = slots.get("subgrupo")
        gran_c = slots.get("granularidade_local")
        ini_c = _extrair_inicio_periodo_slots(
            slots.get("periodo_canonico"),
            papel,
            periodo_texto=slots.get("periodo"),
        )
        ok_c, mot_c = combinacao_executar_compativel(
            str(slots["agravo"]),
            str(slots["metrica"]),
            subgrupo=(str(sub_c) if sub_c is not None else None),
            granularidade_local=(str(gran_c) if gran_c is not None else None),
            inicio_periodo=ini_c,
        )
        if not ok_c:
            raise ValueError(mot_c or "combinação incompatível em clarificar")
    conjuntos_exec_todos = {frozenset(v) for v in _SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE.values()}
    preenchidos_ent = frozenset(
        k for k in ("agravo", "metrica", "local", "periodo", "subgrupo") if slots.get(k) is not None
    )
    if tipo == "ausencia_slot":
        if ausente not in SLOTS_OBRIGATORIOS_EXECUTAR:
            raise ValueError(f"ausencia_slot não pode omitir apenas slot defaultável: {ausente!r}")
        if preenchidos_ent in conjuntos_exec_todos:
            raise ValueError(f"clarificar/ausencia_slot colide com executar entre densidades: {sorted(preenchidos_ent)}")
        if "n_interpretacoes" in slots and slots["n_interpretacoes"] is not None:
            raise ValueError("n_interpretacoes só é permitido fora de ausencia_slot")
        return
    leituras = slots.get("leituras_possiveis")
    unicas = {str(x).strip() for x in leituras} if isinstance(leituras, (list, tuple)) else set()
    if not isinstance(leituras, (list, tuple)) or len(unicas) < 2 or "" in unicas:
        raise ValueError("clarificar não-ausência exige >= 2 leituras_possiveis distintas")
    n_int = int(slots.get("n_interpretacoes", 0))
    if n_int < 2 or n_int != len(leituras):
        raise ValueError("n_interpretacoes inconsistente com leituras_possiveis")


def _validar_slots_ood(slots: dict[str, Any], decisao: str, papel: str, ano_eff: int) -> None:
    chave_mot = "motivo_impossivel" if decisao == "nao_respondível" else "motivo_fora_escopo"
    cod = str(slots.get(chave_mot, ""))
    cat = CATEGORIAS_OOD_POR_CODIGO.get(cod)
    if cat is None or cat.decisao_alvo != decisao or papel not in cat.papeis_autorizados:
        raise ValueError(f"categoria OOD inválida para papel={papel!r}, decisao={decisao!r}: {cod!r}")
    if int(slots.get("ano_referencia", ano_eff)) != ano_eff:
        raise ValueError("ano_referencia inconsistente no slot OOD")


class ValidadoresRecursos:
    """Validadores semânticos estritos para garantir consistência antes da realização LLM."""

    @staticmethod
    def validar_slots_semantica(slots: dict[str, Any], *, papel: str, ano_referencia: int | None = None) -> None:
        decisao = str(slots.get("decisao", ""))
        densidade = str(slots.get("densidade_slots", ""))
        _validar_parametros_basicos(papel, decisao, densidade)
        _validar_intencao_k5(slots, decisao)
        ano_eff = ano_referencia if ano_referencia is not None else ENVELOPES_TEMPORAIS_POR_PAPEL[papel].data_referencia.year

        if decisao == "documental":
            _validar_slots_documental(slots, papel)
        elif decisao == "executar":
            _validar_slots_executar(slots, papel)
        elif decisao == "clarificar":
            _validar_slots_clarificar(slots, densidade, papel)
        else:
            _validar_slots_ood(slots, decisao, papel, ano_eff)

    @staticmethod
    def construir_contexto_operacional(
        slots: dict[str, Any],
        *,
        papel: str,
        ano_referencia: int | None = None,
    ) -> ContextoOperacional:
        ValidadoresRecursos.validar_slots_semantica(slots, papel=papel, ano_referencia=ano_referencia)
        ano_eff = ano_referencia if ano_referencia is not None else ENVELOPES_TEMPORAIS_POR_PAPEL[papel].data_referencia.year
        conhecidos = tuple(
            k for k in ("agravo", "metrica", "local", "periodo", "subgrupo", "tema_documental") if k in slots
        )
        return ContextoOperacional(
            papel=papel,
            cenario_canonico_id=str(slots.get("cenario_canonico_id", slots["decisao"])),
            ano_referencia=ano_eff,
            slots_conhecidos=tuple(slots.get("slots_conhecidos", conhecidos)),
            slot_ausente_ou_ambiguo=slots.get("slot_ausente_ou_ambiguo"),
        )


def sortear_combinacao_slots(
    *,
    papel: str,
    decisao: str,
    densidade: str,
    rng: random.Random,
    ancoras_manuais: list[AncoraDocumental],
    cursor_manual: int,
    ano_referencia: int | None = None,
    agravo_forcado: str | None = None,
    local_forcado: str | None = None,
    periodo_forcado: str | None = None,
    periodo_canonico_forcado: PeriodoCanonico | None = None,
    metrica_forcada: str | None = None,
    no_conectado_dag: bool = False,
    slots_bloqueados_clarificar: set[str] | None = None,
    ancoras_excluidas: set[str] | None = None,
    motivos_ood_excluidos: set[str] | None = None,
    motivos_ood_proibidos: set[str] | None = None,
) -> tuple[dict[str, Any], int]:
    """Gera e valida combinação semanticamente coerente de slots conforme contratos K5 / ADR-007."""
    _validar_parametros_basicos(papel, decisao, densidade)
    if decisao == "documental":
        slots, novo_cursor = _preencher_slots_documental(
            ancoras_manuais=ancoras_manuais,
            cursor_manual=cursor_manual,
            agravo_forcado=agravo_forcado,
            densidade=densidade,
            rng=rng,
            exigir_agravo_vinculado=no_conectado_dag,
            ancoras_excluidas=ancoras_excluidas,
        )
    else:
        perfil = AGRAVOS_POR_NOME[agravo_forcado] if agravo_forcado in AGRAVOS_POR_NOME else rng.choice(PERFIS_AGRAVOS)
        novo_cursor = cursor_manual
        if decisao == "executar":
            slots = _preencher_slots_executar(
                papel=papel,
                perfil=perfil,
                densidade=densidade,
                rng=rng,
                local_forcado=local_forcado,
                periodo_forcado=periodo_forcado,
                periodo_canonico_forcado=periodo_canonico_forcado,
                metrica_forcada=metrica_forcada,
            )
        elif decisao == "clarificar":
            slots = _preencher_slots_clarificar(
                papel=papel,
                perfil=perfil,
                densidade=densidade,
                rng=rng,
                local_forcado=local_forcado,
                periodo_forcado=periodo_forcado,
                periodo_canonico_forcado=periodo_canonico_forcado,
                metrica_forcada=metrica_forcada,
                slots_bloqueados_clarificar=slots_bloqueados_clarificar,
            )
        else:
            slots = _preencher_slots_ood(
                papel=papel,
                decisao=decisao,
                perfil=perfil,
                densidade=densidade,
                ano_referencia=ano_referencia,
                rng=rng,
                local_forcado=local_forcado,
                exigir_agravo_ood=no_conectado_dag,
                motivos_ood_excluidos=motivos_ood_excluidos,
                motivos_ood_proibidos=motivos_ood_proibidos,
            )

    ValidadoresRecursos.validar_slots_semantica(slots, papel=papel, ano_referencia=ano_referencia)
    return slots, novo_cursor
