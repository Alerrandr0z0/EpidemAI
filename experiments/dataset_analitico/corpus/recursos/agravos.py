"""Catálogo de agravos, métricas, subgrupos epidemiológicos e regras de compatibilidade."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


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
    aliases_documentais: tuple[str, ...] = ()

    @property
    def aliases_ancoragem_documental(self) -> tuple[str, ...]:
        """Aliases específicos usados na ancoragem documental (evita guarda-chuvas multi-etiológicos)."""
        return self.aliases_documentais or self.aliases_busca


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
        aliases_documentais=(
            "meningocócica",
            "meningococica",
            "meningococo",
            "neisseria meningitidis",
            "n. meningitidis",
            "doença meningocócica",
            "doenca meningococica",
        ),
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
        aliases_documentais=("hepatite a", "vírus da hepatite a", "virus da hepatite a", "hav", "anti-hav"),
    ),
    PerfilAgravo(
        nome="hepatite B",
        grupo_sindromico="hepatico",
        aliases_busca=("hepatite b", "hepatites virais"),
        metricas_compativeis=_METRICAS_BASE_NOTIFICACAO,
        subgrupos_compativeis=_subgrupos_para_agravo("hepatite B"),
        aliases_documentais=("hepatite b", "vírus da hepatite b", "virus da hepatite b", "hbv", "hbsag", "anti-hbc", "anti-hbs"),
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


def _validar_parametros_basicos(papel: str, decisao: str, densidade: str) -> None:
    if papel not in PAPEIS_OFICIAIS_RECURSOS:
        raise ValueError(f"papel desconhecido fora do contrato ADR-007: {papel!r}")
    if decisao not in DECISOES_VALIDAS_K5:
        raise ValueError(f"decisão K5 inválida: {decisao!r}")
    if densidade not in DENSIDADES_SLOTS:
        raise ValueError(f"densidade de slots inválida: {densidade!r}")
