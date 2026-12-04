"""Contratos estruturais de inferência NLU offline (ADR-008 Fatia 2)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from .servico import ResultadoNLU


@runtime_checkable
class AnalisadorNLU(Protocol):
    """Contrato estrutural para preditores NLU (ex.: ``ServicoNLU``)."""

    def predizer(self, pergunta: str, historico: list[str]) -> ResultadoNLU: ...


__all__ = ["AnalisadorNLU"]
