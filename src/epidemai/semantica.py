"""
CLASSIFICADOR SEMÂNTICO BI-ENCODER (FATIA 2, V2)
=================================================
Substitui listas estáticas de palavras neutras (GLUE_WORDS) por embeddings densos.
Utiliza protótipos canônicos de métricas, dimensões e domínios proibidos, calculando
similaridade cosseno via produto escalar vetorial (latência <= 1ms após embedding).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .vocabulario import DimensaoID, MetricaID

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
        dominios_proibidos = self.detectar_dominios_nao_suportados(texto)

        t_norm = _remover_acentos(texto)
        metrica_identificada: MetricaID | None = None
        score_metrica = 0.0

        # 1. Taxas e proporções compostas
        if ("taxa" in t_norm or "proporcao" in t_norm or "percentual" in t_norm or "porcentagem" in t_norm or "chance" in t_norm):
            if any(w in t_norm for w in ["morte", "morrer", "obito", "letalidade", "falec"]):
                metrica_identificada = MetricaID.LETALIDADE_ENCERRADOS
                score_metrica = 0.95
            elif "uti" in t_norm and ("hospital" in t_norm or "interna" in t_norm):
                metrica_identificada = MetricaID.TAXA_UTI_HOSPITALIZADOS
                score_metrica = 0.95

        # 2. Heurísticas de reforço semântico para formas coloquiais comuns
        if metrica_identificada is None:
            if any(w in t_norm for w in ["morreram", "morreu", "faleceram", "faleceu", "falecimento", "perderam a vida", "perdeu a vida", "obito", "obitos", "mortes", "morte", "vitimas fatais", "vitima fatal"]):
                metrica_identificada = MetricaID.OBITOS_TOTAIS
                score_metrica = 0.95
            elif any(w in t_norm for w in ["letalidade", "taxa de morte", "chance de morrer", "taxa de letalidade"]):
                metrica_identificada = MetricaID.LETALIDADE_ENCERRADOS
                score_metrica = 0.95
            elif any(w in t_norm for w in ["respirador", "ventilador", "intubad", "entubad"]):
                metrica_identificada = MetricaID.SUPORTE_VENTILATORIO
                score_metrica = 0.95
            elif any(w in t_norm for w in ["uti", "terapia intensiva"]):
                metrica_identificada = MetricaID.INTERNACOES_UTI
                score_metrica = 0.95
            elif any(w in t_norm for w in ["total de casos", "numero de casos", "quantos casos", "volume de casos"]):
                metrica_identificada = MetricaID.CASOS_NOTIFICADOS
                score_metrica = 0.95
            elif any(w in t_norm for w in ["hospitalizad", "hospitalizacao", "internad", "internacao"]):
                metrica_identificada = MetricaID.HOSPITALIZACOES_TOTAIS
                score_metrica = 0.90

        # Se não resolvido pelo reforço e encoder disponível, usa similaridade densa
        if metrica_identificada is None and self._metricas_emb is not None:
            q_vec = self._vetorizar(texto)
            if q_vec is not None:
                sims_m = np.dot(self._metricas_emb, q_vec)
                max_idx = int(np.argmax(sims_m))
                if sims_m[max_idx] >= tau_metrica:
                    metrica_identificada = self._metricas_rotulos[max_idx]
                    score_metrica = float(sims_m[max_idx])

        # Dimensões (apenas se indicar distribuição/agregação genuína ou dimensão canônica)
        dimensao_identificada: DimensaoID | None = None
        score_dim = 0.0

        if re.search(
            r"\b(agentes?\s+etiologic[oa]s?|etiologia|classificacao\s+final|quais\s+(?:os\s+)?agentes|principal\s+agente)\b",
            t_norm,
        ):
            dimensao_identificada = DimensaoID.CLASSI_FIN
            score_dim = 0.95
        elif re.search(
            r"\b(por\s+bairros?|nos\s+bairros|em\s+cada\s+bairro|quais\s+(?:os\s+)?bairros?|ranking\s+(?:de\s+)?bairros?|bairros?\s+com\s+mais|qual\s+bairro\s+teve\s+mais|distribuicao\s+(?:por\s+|de\s+)?bairros?)\b",
            t_norm,
        ):
            dimensao_identificada = DimensaoID.BAIRRO
            score_dim = 0.95
        elif re.search(
            r"\b(por\s+ano|a\s+cada\s+ano|ao\s+longo\s+dos\s+anos|distribuicao\s+anual|serie\s+anual|serie\s+historica|evolucao\s+anual|em\s+cada\s+ano)\b",
            t_norm,
        ):
            dimensao_identificada = DimensaoID.ANO_EPI
            score_dim = 0.95
        elif re.search(
            r"\b(por\s+sexo|por\s+genero|distribuicao\s+por\s+sexo|entre\s+homens\s+e\s+mulheres)\b",
            t_norm,
        ):
            dimensao_identificada = DimensaoID.SEXO
            score_dim = 0.95
        elif re.search(
            r"\b(por\s+mes|a\s+cada\s+mes|distribuicao\s+por\s+mes|sazonalidade\s+mensal|mes\s+com\s+mais)\b",
            t_norm,
        ):
            dimensao_identificada = DimensaoID.MES
            score_dim = 0.95
        elif re.search(
            r"\b(por\s+zona|distribuicao\s+por\s+zona|comparacao\s+urbana\s+e\s+rural)\b",
            t_norm,
        ):
            dimensao_identificada = DimensaoID.ZONA
            score_dim = 0.95

        return ResultadoIntencaoSemantica(
            metrica=metrica_identificada,
            score_metrica=score_metrica,
            dimensao=dimensao_identificada,
            score_dimensao=score_dim,
            dominios_nao_suportados=dominios_proibidos,
        )


_INSTANCIA_GLOBAL: ClassificadorSemanticoBiEncoder | None = None


def obter_classificador_semantico() -> ClassificadorSemanticoBiEncoder:
    global _INSTANCIA_GLOBAL
    if _INSTANCIA_GLOBAL is None:
        _INSTANCIA_GLOBAL = ClassificadorSemanticoBiEncoder(carregar_modelo=True)
    return _INSTANCIA_GLOBAL
