"""Módulo-folha com padrões regex, vocabulários e primitivas puras de consulta.

Isolado sem dependências internas para quebrar ciclos entre roteador, pipeline
e estado conversacional.
"""
from __future__ import annotations

import re
from typing import Any
import unicodedata


def _normalizar_texto(s: str) -> str:
    """Remove diacríticos, acentos e pontuações para correspondência robusta."""
    nfd = unicodedata.normalize("NFD", s or "")
    sem_pont = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return " ".join(sem_pont.lower().split())


_OUTROS_AGRAVOS: dict[str, str] = {
    "dengue": "DENGUE",
    "chikungunya": "CHIKUNGUNYA",
    "zika": "ZIKA",
    "febre amarela": "FEBRE_AMARELA",
    "malaria": "MALARIA",
    "leishmaniose": "LEISHMANIOSE",
    "leptospirose": "LEPTOSPIROSE",
    "raiva": "RAIVA",
    "tuberculose": "TUBERCULOSE",
    "hanseniase": "HANSENIASE",
    "varicela": "VARICELA",
    "meningite": "MENINGITE",
    "mpox": "MPOX",
    "poliomielite": "POLIOMIELITE",
    "sarampo": "SARAMPO",
    "coqueluche": "COQUELUCHE",
    "difteria": "DIFTERIA",
    "rubeola": "RUBEOLA",
    "rubéola": "RUBEOLA",
    "tetano": "TETANO",
    "tétano": "TETANO",
    "caxumba": "CAXUMBA",
    "colera": "COLERA",
    "cólera": "COLERA",
    "botulismo": "BOTULISMO",
    "chagas": "CHAGAS",
    "rotavirose": "ROTAVIROSE",
    "hantavirose": "HANTAVIROSE",
    "febre maculosa": "FEBRE_MACULOSA",
    "esquistossomose": "ESQUISTOSSOMOSE",
}

_TERMOS_SRAG: set[str] = {
    "srag", "sivep", "gripe", "influenza", "covid", "covid-19", "coronavirus",
    "vsr", "virus sincicial", "sindrome respiratoria", "respiratorio",
    "h1n1", "h3n2", "flurona", "sarscov2", "sars-cov-2", "sindrome gripal",
    "oseltamivir", "tamiflu", "gestante", "gestantes",
}

_AGRAVOS_SRAG_NUCLEO: set[str] = _TERMOS_SRAG - {
    "gestante", "gestantes", "oseltamivir", "tamiflu", "respiratorio"
}

# Expressões que indicam perguntas conceituais ou metodológicas sobre métricas
_PADROES_CONCEITUAIS: list[str] = [
    r"\bo que e (a )?(taxa de )?letalidade\b",
    r"\bo que significa (a )?(taxa de )?letalidade\b",
    r"\bo que e (a )?(taxa de )?mortalidade\b",
    r"\bqual (e )?a diferenca entre letalidade e mortalidade\b",
    r"\bcomo (?:e|se) calcula(?:r|da|do)?( a)? (?:taxa de )?letalidade\b",
    r"\bcomo calcula(?:r|da|do)?( a)? (?:taxa de )?letalidade\b",
    r"\bqual (e )?a formula da letalidade\b",
    r"\bo que e srag\b",
    r"\bo que significa srag\b",
    r"\bqual a definicao de srag\b",
]

_PADROES_DOCUMENTAL: list[str] = [
    r"\bo que diz\b",
    r"\bo que preconiza\b",
    r"\bo que orienta\b",
    r"\bqual ([eé] )?a definicao\b",
    r"\bqual ([eé] )?a conduta\b",
    r"\bqual o prazo\b",
    r"\bcomo deve ser feito\b",
    r"\bcomo coletar\b",
    r"\bquando ([eé] )?indicad[ao]\b",
    r"\bquais\s+(?:[eé]\s+)?(?:os\s+)?crit[eé]rios\b",
    r"\bcrit[eé]rios\s+(?:que\s+)?defin\w*\b",
    r"\bdefin(?:e|em|i[cç][aã]o)\s+de\s+notifica[cç][aã]o\b",
    r"\bcriterios clinicos\b",
    r"\bgrupos prioritarios\b",
    r"\bsinais de alerta\b",
    r"\bconduta\b",
    r"\bnota tecnica\b",
    r"\bguia de vigilancia\b",
    r"\bprotocolo\b",
    r"\bmanual\b",
    r"\bdiretri(?:z|zes|s)\b",
    r"\bmanejo clinico\b",
    r"\btratamento\b",
    r"\bfluxograma\b",
    r"\bisolamento\b",
    r"\bquarentena\b",
    r"\bpreven[cç][aã]o\b",
    r"\bprevenir\b",
    r"\bsintomas?\b",
    r"\bdiagn[oó]stico\b",
    r"\bvacina[cç][aã]o\b",
    r"\bvacinas?\b",
    r"\bminist[eé]rio da sa[uú]de\b",
]

_PADROES_DADOS: list[str] = [
    r"\bquantos?\b",
    r"\bquantas?\b",
    r"\bqual o total\b",
    r"\btotal de\b",
    r"\bnumero de\b",
    r"\bmaior numero\b",
    r"\bmenor numero\b",
    r"\btaxa de letalidade\b",
    r"\bqual (foi|e|a) letalidade\b",
    r"\bletalidade de\b",
    r"\bletalidade em\b",
    r"\bletalidade por\b",
    r"\bletalidade entre\b",
    r"\bbairros?\b",
    r"\bdistribuicao\b",
    r"\bserie historica\b",
    r"\bpico de\b",
    r"\bproporcao\b",
    r"\bporcentagem\b",
    r"\bpercentual\b",
    r"\bhouve (algum|casos?|obitos?)\b",
    r"\bobitos por srag\b",
    r"\btaxa de ocupacao\b",
    r"\bcasos notificados\b",
    r"\bcasos confirmados\b",
    r"\b(morreram|morreu|faleceram|faleceu|perderam a vida|perdeu a vida|foram a obito|foi a obito)\b",
    r"\b(usaram respirador|usou respirador|foram intubad[oa]s?|foi intubad[oa]|entubad[oa]s?)\b",
    r"\b(foram para (?:a )?uti|foi para (?:a )?uti|ficaram na uti|ficou na uti)\b",
    r"\b(em\s+)?todos\s+os\s+casos\b",
    r"\b(nao\s+)?(?:tem|ha|existe|tiveram|teve|houve|existem)\s+(?:nenhum|algum|casos?|obitos?|mortes?)\b",
    r"\bnao\s+(?:tem\s+)?(?:nenhum|nenhuma|algum|alguma)\b",
    r"\b(?:nenhum|nenhuma|algum|alguma)\s+(?:homem|mulher|paciente|caso|obito|morte)\b",
    r"\bcasos\s+(?:de\s+homens|de\s+mulheres|em|no\s+bairro|na\s+zona)\b",
    r"\binternacoes em uti\b",
    r"\branking\b",
    r"\btop\s*\d+\b",
    r"\bagentes?\s+etiologic[oa]s?\b",
    r"\betiologia\b",
    r"\bclassificacao\s+final\b",
    r"\bprincipal\s+agente\b",
]


def tem_intencao_conceitual_ou_documental(pergunta: str) -> bool:
    """Verifica se a pergunta possui intenção clínica, normativa ou conceitual pura."""
    texto = _normalizar_texto(pergunta)
    return any(
        re.search(p, texto)
        for p in (_PADROES_CONCEITUAIS + _PADROES_DOCUMENTAL)
    )


def _eh_pergunta_dependente(pergunta: str, historico: list[dict[str, Any]] | None) -> bool:
    """True se a pergunta é elíptica/dependente de contexto conversacional.

    Retorna False imediatamente sem histórico (a primeira mensagem é
    autônoma), para perguntas conceituais/metodológicas (não se ancoram
    num agravo) e quando a própria pergunta já nomeia um agravo.
    Qualquer pergunta clínica/epidemiológica em diálogo subsequente que
    não nomeie explicitamente um agravo herda o tópico ativo da conversa.
    """
    if not historico:
        return False

    t = _normalizar_texto(pergunta)

    if any(re.search(p, t) for p in _PADROES_CONCEITUAIS):
        return False

    if (any(re.search(rf"\b{re.escape(k)}\b", t) for k in _OUTROS_AGRAVOS)
            or any(re.search(rf"\b{re.escape(x)}\b", t) for x in _AGRAVOS_SRAG_NUCLEO)):
        return False

    return True


def normalizar_bairro_slot(bairro: str) -> str:
    """Normaliza texto de bairro removendo acentuação, espaços extras e convertendo para maiúsculas."""
    nfd = unicodedata.normalize("NFD", bairro or "")
    sem_pont = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return " ".join(sem_pont.strip().upper().split())


def mapear_sexo_slot(sexo: str) -> str:
    """Normaliza texto/código de sexo para representação canônica ('M', 'F' ou 'I')."""
    s = _normalizar_texto(sexo)
    if s in {"m", "masculino", "homem", "homens", "garoto", "garotos", "menino", "meninos"}:
        return "M"
    if s in {"f", "feminino", "mulher", "mulheres", "garota", "garotas", "menina", "meninas"}:
        return "F"
    if s in {"i", "ignorado", "indeterminado", "sem informacao", "nao informado"}:
        return "I"
    return (sexo or "").strip().upper()


__all__ = [
    "_AGRAVOS_SRAG_NUCLEO",
    "_OUTROS_AGRAVOS",
    "_PADROES_CONCEITUAIS",
    "_PADROES_DADOS",
    "_PADROES_DOCUMENTAL",
    "_TERMOS_SRAG",
    "_eh_pergunta_dependente",
    "_normalizar_texto",
    "mapear_sexo_slot",
    "normalizar_bairro_slot",
    "tem_intencao_conceitual_ou_documental",
]
