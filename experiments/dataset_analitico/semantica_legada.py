"""
CLASSIFICADOR HISTÓRICO BI-ENCODER — SOMENTE COMPARAÇÃO EXPERIMENTAL
=================================================
Preservado para caracterização; não integra o runtime nem o wheel do serviço.
Utiliza protótipos canônicos de métricas, dimensões e domínios proibidos, calculando
similaridade cosseno via produto escalar vetorial (latência <= 1ms após embedding).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import numpy as np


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

log = logging.getLogger(__name__)

# Protótipos canônicos de métricas em linguagem natural
PROTOTIPOS_METRICAS: dict[MetricaID, list[str]] = {
    MetricaID.CASOS_NOTIFICADOS: [
        "total de casos notificados de SRAG",
        "qual o total de casos",
        "número total de casos registrados",
        "quantas notificações foram registradas no sistema",
        "quantas pessoas pegaram ou tiveram a gripe",
        "quantos casos apareceram em Mossoró",
        "volume geral de doentes notificados",
    ],
    MetricaID.OBITOS_TOTAIS: [
        "total de óbitos e mortes confirmadas",
        "quantas pessoas faleceram ou perderam a vida",
        "quantas vítimas fatais não resistiram à doença",
        "número de mortes registradas por SRAG",
        "quantos morreram de gripe",
        "quantos foram a óbito",
    ],
    MetricaID.INTERNACOES_UTI: [
        "internações em UTI e leitos de cuidados intensivos",
        "quantos pacientes graves foram para terapia intensiva",
        "quantos ficaram internados na UTI",
        "precisaram de leito de UTI",
        "foram para o leito crítico de UTI",
    ],
    MetricaID.SUPORTE_VENTILATORIO: [
        "pacientes em ventilação mecânica e suporte respiratório",
        "quantas pessoas foram intubadas ou entubadas",
        "quantos precisaram usar respirador ou ventilador",
        "pacientes que precisaram de aparelho para respirar",
    ],
    MetricaID.LETALIDADE_ENCERRADOS: [
        "taxa de letalidade oficial entre casos encerrados",
        "qual a porcentagem de mortes entre os infectados",
        "qual a chance de morrer de SRAG",
        "proporção de óbitos sobre os casos desfechados",
        "taxa de mortalidade entre os casos",
    ],
    MetricaID.TAXA_UTI_HOSPITALIZADOS: [
        "taxa de UTI entre os pacientes hospitalizados",
        "qual a porcentagem dos internados que foram para UTI",
        "proporção de hospitalizados que precisaram de terapia intensiva",
    ],
    MetricaID.HOSPITALIZACOES_TOTAIS: [
        "total de pacientes hospitalizados e internados",
        "quantas internações hospitalares ocorreram",
        "quantas pessoas foram internadas no hospital",
    ],
    MetricaID.CASOS_CONFIRMADOS: [
        "casos confirmados com diagnóstico positivo",
        "quantos testaram positivo para covid ou gripe",
        "confirmação laboratorial ou clínica de SRAG",
    ],
}

PROTOTIPOS_DIMENSOES: dict[DimensaoID, list[str]] = {
    DimensaoID.BAIRRO: [
        "distribuição por bairro ou localidade",
        "quais bairros tiveram mais casos ou mortes",
        "ranking dos bairros de Mossoró",
        "casos em cada bairro",
    ],
    DimensaoID.ANO_EPI: [
        "distribuição anual ou evolução temporal",
        "série histórica ao longo dos anos",
        "casos em cada ano de 2020 a 2025",
        "ano com maior pico",
    ],
    DimensaoID.SEXO: [
        "distribuição entre homens e mulheres",
        "casos divididos por sexo ou gênero",
        "quem adoeceu mais masculino ou feminino",
    ],
    DimensaoID.ZONA: [
        "comparação entre zona urbana e zona rural",
        "distribuição por zona territorial",
    ],
    DimensaoID.MES: [
        "distribuição por mês do ano",
        "sazonalidade mensal dos casos",
        "mês com mais registros",
    ],
    DimensaoID.CLASSI_FIN: [
        "distribuição por agente etiológico ou causa",
        "qual foi o principal agente etiológico",
        "quais os vírus e etiologia mais frequentes",
        "classificação final dos casos de SRAG",
    ],
}

PROTOTIPOS_NAO_SUPORTADOS: dict[str, list[str]] = {
    "vacina": [
        "quantos tomaram a vacina ou estão vacinados",
        "cobertura vacinal e doses da vacina da gripe",
        "pacientes imunizados ou não vacinados",
        "taxa de vacinação e percentual de vacina",
    ],
    "comorbidade": [
        "pacientes com diabetes hipertensão obesidade ou cardiopatia",
        "quantos tinham doenças pré-existentes ou comorbidades",
        "pessoas com pressão alta problemas cardíacos ou asmáticos",
        "fumantes ou gestantes ou puérperas",
    ],
    "sintomas_especificos": [
        "pacientes que apresentaram febre tosse ou dor de garganta",
        "quantos tiveram perda de olfato ou diarreia",
    ],
    "medicamentos": [
        "quantos tomaram oseltamivir ou tamiflu ou antibiótico",
        "uso de cloroquina ou antiviral",
    ],
    "raca_etnia": [
        "distribuição por raça cor ou etnia",
        "quantos negros brancos pardos ou indígenas",
    ],
    "ocupacao": [
        "profissionais de saúde médicos enfermeiros",
        "distribuição por ocupação profissional ou emprego",
    ],
    "unidade_micro": [
        "casos atendidos na UBS ou posto de saúde",
        "dados por CEP ou código postal ou rua",
    ],
    "outro_agravo": [
        "casos de dengue zika chikungunya ou malária",
    ],
}


def _remover_acentos(s: str) -> str:
    import unicodedata

    nfd = unicodedata.normalize("NFD", s or "")
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn").lower()


@dataclass
class ResultadoIntencaoSemantica:
    metrica: MetricaID | None = None
    score_metrica: float = 0.0
    dimensao: DimensaoID | None = None
    score_dimensao: float = 0.0
    dominios_nao_suportados: list[str] = field(default_factory=list)


class ClassificadorSemanticoBiEncoder:
    def __init__(
        self,
        modelo_nome: str = "hotchpotch/bekko-embedding-v1-a25m",
        carregar_modelo: bool = True,
        encoder_fn: Callable[[list[str]], np.ndarray] | None = None,
    ):
        self.modelo_nome = modelo_nome
        self._encoder_fn = encoder_fn
        self._modelo = None

        self._metricas_rotulos: list[MetricaID] = []
        self._metricas_textos: list[str] = []
        self._metricas_emb: np.ndarray | None = None

        self._dimensoes_rotulos: list[DimensaoID] = []
        self._dimensoes_textos: list[str] = []
        self._dimensoes_emb: np.ndarray | None = None

        self._recusas_rotulos: list[str] = []
        self._recusas_textos: list[str] = []
        self._recusas_emb: np.ndarray | None = None

        if carregar_modelo and encoder_fn is None:
            self._carregar_sentence_transformers()
        if self._encoder_fn is not None:
            self.inicializar_matrizes()

    def _carregar_sentence_transformers(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer

            self._modelo = SentenceTransformer(self.modelo_nome)
            self._encoder_fn = lambda textos, **kw: self._modelo.encode(
                textos, normalize_embeddings=True, **kw
            )
            self.inicializar_matrizes()
        except Exception as e:
            log.warning("SentenceTransformer não pôde ser carregado: %s", e)

    def inicializar_matrizes(self) -> None:
        if self._encoder_fn is None:
            return

        # 1. Métricas
        self._metricas_rotulos = []
        self._metricas_textos = []
        for m, textos in PROTOTIPOS_METRICAS.items():
            for t in textos:
                self._metricas_rotulos.append(m)
                self._metricas_textos.append(t)
        self._metricas_emb = np.asarray(self._encoder_fn(self._metricas_textos), dtype=np.float32)

        # 2. Dimensões
        self._dimensoes_rotulos = []
        self._dimensoes_textos = []
        for d, textos in PROTOTIPOS_DIMENSOES.items():
            for t in textos:
                self._dimensoes_rotulos.append(d)
                self._dimensoes_textos.append(t)
        self._dimensoes_emb = np.asarray(self._encoder_fn(self._dimensoes_textos), dtype=np.float32)

        # 3. Recusas / Domínios Proibidos
        self._recusas_rotulos = []
        self._recusas_textos = []
        for dom, textos in PROTOTIPOS_NAO_SUPORTADOS.items():
            for t in textos:
                self._recusas_rotulos.append(dom)
                self._recusas_textos.append(t)
        self._recusas_emb = np.asarray(self._encoder_fn(self._recusas_textos), dtype=np.float32)

    def _vetorizar(self, texto: str) -> np.ndarray | None:
        if self._encoder_fn is None:
            return None
        res = self._encoder_fn([texto])
        vec = np.asarray(res[0], dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def detectar_dominios_nao_suportados(self, texto: str, tau_recusa: float = 0.58) -> list[str]:
        """Detecta se o texto menciona domínios não cobertos pelo catálogo analítico."""
        t_low = _remover_acentos(texto)
        dominios_detectados: set[str] = set()

        gatilhos_diretos = {
            "vacina": ["vacin", "imuniz", "dose"],
            "comorbidade": ["diabet", "hipertens", "cardiopat", "obes", "comorbidad", "asma", "fumant", "gestant", "puerpera"],
            "sintomas_especificos": ["febre", "tosse", "coriza", "garganta", "diarreia"],
            "medicamentos": ["tamiflu", "oseltamivir", "antibiotic", "cloroquina"],
            "raca_etnia": ["raca", "etnia", "indigena", "quilombola"],
            "ocupacao": ["profissao", "ocupacao", "medico", "enfermeir"],
            "unidade_micro": ["ubs", "posto de saude", "cep", "unidade basica"],
            "outro_agravo": ["dengue", "zika", "chikungunya", "malaria"],
        }
        for dom, palavras in gatilhos_diretos.items():
            if any(p in t_low for p in palavras):
                dominios_detectados.add(dom)

        if self._recusas_emb is not None and len(self._recusas_emb) > 0:
            q_vec = self._vetorizar(texto)
            if q_vec is not None:
                sims = np.dot(self._recusas_emb, q_vec)
                for idx, s in enumerate(sims):
                    if s >= tau_recusa:
                        dominios_detectados.add(self._recusas_rotulos[idx])

        return sorted(list(dominios_detectados))

    def classificar_intencao(
        self,
        texto: str,
        tau_metrica: float = 0.40,
        tau_dimensao: float = 0.45,
    ) -> ResultadoIntencaoSemantica:
        """Classifica a intenção métrica e dimensão a partir do texto."""
        del tau_dimensao  # mantido na assinatura pública por compatibilidade
        dominios_proibidos = self.detectar_dominios_nao_suportados(texto)
        t_norm = _remover_acentos(texto)

        metrica_identificada, score_metrica = _identificar_metrica_heuristica(t_norm)
        if metrica_identificada is None:
            metrica_identificada, score_metrica = _classificar_metrica_densa(
                self, texto, tau_metrica
            )

        dimensao_identificada, score_dim = _identificar_dimensao_heuristica(t_norm)
        return ResultadoIntencaoSemantica(
            metrica=metrica_identificada,
            score_metrica=score_metrica,
            dimensao=dimensao_identificada,
            score_dimensao=score_dim,
            dominios_nao_suportados=dominios_proibidos,
        )


_TERMOS_PROPORCAO = ("taxa", "proporcao", "percentual", "porcentagem", "chance")

_REGRAS_METRICA_COLOQUIAL: tuple[tuple[tuple[str, ...], MetricaID, float], ...] = (
    (
        (
            "morreram", "morreu", "faleceram", "faleceu", "falecimento",
            "perderam a vida", "perdeu a vida", "obito", "obitos", "mortes",
            "morte", "vitimas fatais", "vitima fatal",
        ),
        MetricaID.OBITOS_TOTAIS,
        0.95,
    ),
    (
        ("letalidade", "taxa de morte", "chance de morrer", "taxa de letalidade"),
        MetricaID.LETALIDADE_ENCERRADOS,
        0.95,
    ),
    (
        ("respirador", "ventilador", "intubad", "entubad"),
        MetricaID.SUPORTE_VENTILATORIO,
        0.95,
    ),
    (("uti", "terapia intensiva"), MetricaID.INTERNACOES_UTI, 0.95),
    (
        ("total de casos", "numero de casos", "quantos casos", "volume de casos"),
        MetricaID.CASOS_NOTIFICADOS,
        0.95,
    ),
    (
        ("hospitalizad", "hospitalizacao", "internad", "internacao"),
        MetricaID.HOSPITALIZACOES_TOTAIS,
        0.90,
    ),
)

_REGRAS_DIMENSAO_SEMANTICA: tuple[tuple[str, DimensaoID], ...] = (
    (
        r"\b(agentes?\s+etiologic[oa]s?|etiologia|classificacao\s+final|quais\s+(?:os\s+)?agentes|principal\s+agente)\b",
        DimensaoID.CLASSI_FIN,
    ),
    (
        r"\b(por\s+bairros?|nos\s+bairros|em\s+cada\s+bairro|quais\s+(?:os\s+)?bairros?|ranking\s+(?:de\s+)?bairros?|bairros?\s+com\s+mais|qual\s+bairro\s+teve\s+mais|distribuicao\s+(?:por\s+|de\s+)?bairros?)\b",
        DimensaoID.BAIRRO,
    ),
    (
        r"\b(por\s+ano|a\s+cada\s+ano|ao\s+longo\s+dos\s+anos|distribuicao\s+anual|serie\s+anual|serie\s+historica|evolucao\s+anual|em\s+cada\s+ano)\b",
        DimensaoID.ANO_EPI,
    ),
    (
        r"\b(por\s+sexo|por\s+genero|distribuicao\s+por\s+sexo|entre\s+homens\s+e\s+mulheres)\b",
        DimensaoID.SEXO,
    ),
    (
        r"\b(por\s+mes|a\s+cada\s+mes|distribuicao\s+por\s+mes|sazonalidade\s+mensal|mes\s+com\s+mais)\b",
        DimensaoID.MES,
    ),
    (
        r"\b(por\s+zona|distribuicao\s+por\s+zona|comparacao\s+urbana\s+e\s+rural)\b",
        DimensaoID.ZONA,
    ),
)


def _identificar_metrica_heuristica(t_norm: str) -> tuple[MetricaID | None, float]:
    """Identifica métrica por regras compostas e heurísticas coloquiais."""
    if any(termo in t_norm for termo in _TERMOS_PROPORCAO):
        if any(w in t_norm for w in ("morte", "morrer", "obito", "letalidade", "falec")):
            return MetricaID.LETALIDADE_ENCERRADOS, 0.95
        if "uti" in t_norm and ("hospital" in t_norm or "interna" in t_norm):
            return MetricaID.TAXA_UTI_HOSPITALIZADOS, 0.95

    for termos, metrica_id, score in _REGRAS_METRICA_COLOQUIAL:
        if any(w in t_norm for w in termos):
            return metrica_id, score

    return None, 0.0


def _identificar_dimensao_heuristica(t_norm: str) -> tuple[DimensaoID | None, float]:
    """Identifica dimensão analítica de agrupamento via padrões canônicos."""
    for padrao, dim_id in _REGRAS_DIMENSAO_SEMANTICA:
        if re.search(padrao, t_norm):
            return dim_id, 0.95
    return None, 0.0


def _classificar_metrica_densa(
    clf: ClassificadorSemanticoBiEncoder, texto: str, tau_metrica: float
) -> tuple[MetricaID | None, float]:
    """Resolve métrica por similaridade vetorial quando regras lexicais não casam."""
    if clf._metricas_emb is None:
        return None, 0.0
    q_vec = clf._vetorizar(texto)
    if q_vec is None:
        return None, 0.0
    sims_m = np.dot(clf._metricas_emb, q_vec)
    max_idx = int(np.argmax(sims_m))
    if sims_m[max_idx] >= tau_metrica:
        return clf._metricas_rotulos[max_idx], float(sims_m[max_idx])
    return None, 0.0


_INSTANCIA_GLOBAL: ClassificadorSemanticoBiEncoder | None = None


def obter_classificador_semantico() -> ClassificadorSemanticoBiEncoder:
    global _INSTANCIA_GLOBAL
    if _INSTANCIA_GLOBAL is None:
        _INSTANCIA_GLOBAL = ClassificadorSemanticoBiEncoder(carregar_modelo=True)
    return _INSTANCIA_GLOBAL
