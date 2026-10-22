"""O pipeline troca recusa por SEM_RESPOSTA sem tocar no texto documental.

Sem LLM real: o duplo devolve exatamente o texto que o modelo devolveria. O
que está sob teste é a decisão de contrato (selo/fontes), não a geração.
"""
from __future__ import annotations

from conftest import hit

from epidemai import settings
from epidemai.context import INSTRUCOES, INSTRUCOES_ANCORA, SEM_RESPOSTA
from epidemai.pipeline import RagPipeline


class FakeLlm:
    def __init__(self, texto: str):
        self.texto = texto

    def chat(self, mensagens) -> str:
        return self.texto

    def chat_stream(self, mensagens):
        yield self.texto


def _pipeline(texto: str) -> RagPipeline:
    p = RagPipeline.__new__(RagPipeline)
    p.cfg = settings
    p.llm = FakeLlm(texto)
    p.recuperar = lambda pergunta: [
        hit(1, corpo="O guia recomenda iniciar oseltamivir após a suspeita.",
            titulo="MANEJO CLÍNICO", pagina=42)
    ]
    return p


def test_recusa_vira_sem_resposta_sem_fontes():
    d = _pipeline(
        "O contexto fornecido não detalha o mecanismo solicitado. [Fonte 1]"
    ).responder("pergunta")

    assert d["selo"] == "SEM_RESPOSTA"
    assert d["resposta"] == SEM_RESPOSTA
    assert d["fontes"] == []
    assert d["guard"]["aprovado"] is True


def test_resposta_documental_continua_documental():
    d = _pipeline(
        "O guia recomenda iniciar oseltamivir após a suspeita [Fonte 1]."
    ).responder("pergunta")

    assert d["selo"] == "DOCUMENTAL"
    assert len(d["fontes"]) == 1
    assert d["fontes"][0]["pagina"] == 42
    assert d["fontes"][0]["trecho"].startswith("O guia recomenda")
    assert "[Fonte 1]" in d["resposta"]


def test_afirmacao_com_nao_continua_documental():
    d = _pipeline(
        "Não há transmissão sustentada entre humanos nesse cenário [Fonte 1]."
    ).responder("pergunta")

    assert d["selo"] == "DOCUMENTAL"


def test_stream_troca_recusa_no_fim():
    eventos = list(_pipeline(
        "Não encontrou."
    ).responder_stream("pergunta"))

    fim = eventos[-1]
    assert fim["tipo"] == "fim"
    assert fim["selo"] == "SEM_RESPOSTA"
    assert fim["resposta"] == SEM_RESPOSTA
    assert fim["fontes"] == []


def test_restricao_extra_so_em_pergunta_com_ancora():
    p = _pipeline("x")

    assert p._instrucoes("Qual o prazo para notificar SRAG?") == INSTRUCOES
    com_ancora = p._instrucoes(
        "Qual a janela de oportunidade do oseltamivir?")
    assert com_ancora == INSTRUCOES + INSTRUCOES_ANCORA


def test_stream_documental_nao_muda():
    eventos = list(_pipeline(
        "O guia recomenda iniciar oseltamivir após a suspeita [Fonte 1]."
    ).responder_stream("pergunta"))

    fim = eventos[-1]
    assert fim["tipo"] == "fim"
    assert fim["selo"] == "DOCUMENTAL"
    assert len(fim["fontes"]) == 1
