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
    "ClienteChatConsulta",
    "OrquestradorConsultas",
    "PlanejadorConsultas",
    "PropostaConsulta",
]
