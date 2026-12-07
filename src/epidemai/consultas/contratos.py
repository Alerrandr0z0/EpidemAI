"""Contratos estruturais de planejamento e orquestração de consultas externas (ADR-008 Fatia 2)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class PropostaConsulta:
    """Representação pública de uma proposta de leitura externa antes de confirmação."""

    operacao: str
    recorte_publico: str
    argumentos: dict[str, Any]
    token: str


@dataclass(frozen=True, slots=True)
class AvaliacaoConsulta:
    """Resultado único de avaliação/planejamento de uma consulta externa."""

    acao: str
    pronta: bool
    resposta: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class SpanExtraido:
    """Span textual extraído por um modelo encoder-only."""

    texto: str
    rotulo: str
    inicio: int
    fim: int
    score: float


@runtime_checkable
class ExtratorSpans(Protocol):
    """Extrator zero-shot de spans para slots e rótulos de guarda."""

    def extrair(self, pergunta: str, rotulos: list[str]) -> list[SpanExtraido]: ...


@runtime_checkable
class ClienteChatConsulta(Protocol):
    def chat(self, mensagens: list[dict[str, Any]], max_tokens: int = ...) -> str: ...


@runtime_checkable
class PlanejadorConsultas(Protocol):
    def planejar(self, pergunta: str, historico: list[dict[str, Any]]) -> Any: ...


@runtime_checkable
class OrquestradorConsultas(Protocol):
    def responder(
        self,
        pergunta: str,
        historico: list[dict[str, Any]],
        confirmacao: str | None = None,
    ) -> dict[str, Any] | None: ...


__all__ = [
    "AvaliacaoConsulta",
    "ClienteChatConsulta",
    "ExtratorSpans",
    "OrquestradorConsultas",
    "PlanejadorConsultas",
    "PropostaConsulta",
    "SpanExtraido",
]
