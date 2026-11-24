"""Contratos estruturais da camada de aplicação (ADR-008 Fatia 2)."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from epidemai.consultas.contratos import OrquestradorConsultas
from epidemai.rag.contratos import PipelineDocumental

ModoAtendimento = Literal["consulta", "rag"]


@dataclass(frozen=True, slots=True)
class PreparoAtendimento:
    """Resultado do estágio inicial de roteamento de uma solicitação de chat."""

    modo: ModoAtendimento
    resposta_consulta: dict[str, Any] | None = None
    pipeline: PipelineDocumental | None = None


@runtime_checkable
class ProvedorConsultas(Protocol):
    """Permite recarga reativa caso ``settings.capacidades_path`` mude em runtime/testes."""

    def obter(self) -> OrquestradorConsultas | None: ...


@runtime_checkable
class DecisorRota(Protocol):
    """Ponto de extensão futuro para acoplamento do roteador NLU v7."""

    def decidir(self, pergunta: str, historico: list[dict[str, Any]]) -> ModoAtendimento: ...


@runtime_checkable
class OrquestradorChatProtocol(Protocol):
    def preparar(
        self,
        pergunta: str,
        historico: list[dict[str, Any]],
        *,
        tem_imagem: bool,
        confirmacao_consulta: str | None = None,
    ) -> PreparoAtendimento: ...

    def responder(
        self,
        preparo: PreparoAtendimento,
        pergunta: str,
        historico: list[dict[str, Any]],
        *,
        midia: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def responder_stream(
        self,
        preparo: PreparoAtendimento,
        pergunta: str,
        historico: list[dict[str, Any]],
        *,
        midia: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]: ...


__all__ = [
    "DecisorRota",
    "ModoAtendimento",
    "OrquestradorChatProtocol",
    "PreparoAtendimento",
    "ProvedorConsultas",
]
