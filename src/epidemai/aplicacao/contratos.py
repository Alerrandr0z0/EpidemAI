"""Contratos estruturais da camada de aplicação (ADR-008 Fatia 2)."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from epidemai.consultas.contratos import OrquestradorConsultas
from epidemai.rag.contratos import PipelineDocumental

ModoAtendimento = Literal["consulta", "rag", "resposta_direta", "multi"]


@dataclass(frozen=True, slots=True)
class SubpedidoRoteamento:
    """Subpedido segmentado pelo NLU para atendimento composto."""

    id: str
    texto: str
    decisao: str
    depende_de: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DecisaoRoteamento:
    """Resultado tipado da decisão de roteamento antes da execução."""

    modo: ModoAtendimento
    resposta_direta: dict[str, Any] | None = None
    telemetria_nlu: dict[str, Any] | None = None
    subpedidos: tuple[SubpedidoRoteamento, ...] = ()
    resposta_consulta: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class PreparoAtendimento:
    """Resultado do estágio inicial de roteamento de uma solicitação de chat."""

    modo: ModoAtendimento
    resposta_consulta: dict[str, Any] | None = None
    pipeline: PipelineDocumental | None = None
    resposta_direta: dict[str, Any] | None = None
    telemetria_nlu: dict[str, Any] | None = None
    subpedidos: tuple[SubpedidoRoteamento, ...] = ()


@runtime_checkable
class ProvedorConsultas(Protocol):
    """Permite recarga reativa caso ``settings.capacidades_path`` mude em runtime/testes."""

    def obter(self) -> OrquestradorConsultas | None: ...


@runtime_checkable
class DecisorRota(Protocol):
    """Contrato de roteamento entre atendimento documental, consulta e resposta direta."""

    def decidir(
        self, pergunta: str, historico: list[dict[str, Any]]
    ) -> ModoAtendimento | DecisaoRoteamento: ...


@runtime_checkable
class OrquestradorChatProtocol(Protocol):
    def preparar(
        self,
        pergunta: str,
        historico: list[dict[str, Any]],
        *,
        tem_imagem: bool,
        confirmacao_consulta: str | None = None,
        permitir_consultas: bool = True,
    ) -> PreparoAtendimento: ...

    def responder(
        self,
        preparo: PreparoAtendimento,
        pergunta: str,
        historico: list[dict[str, Any]],
        *,
        midia: dict[str, Any] | None = None,
        ignorar_cache: bool = False,
    ) -> dict[str, Any]: ...

    def responder_stream(
        self,
        preparo: PreparoAtendimento,
        pergunta: str,
        historico: list[dict[str, Any]],
        *,
        midia: dict[str, Any] | None = None,
        latencia_consulta_s: float | None = None,
        ignorar_cache: bool = False,
    ) -> Iterator[dict[str, Any]]: ...


__all__ = [
    "DecisaoRoteamento",
    "DecisorRota",
    "ModoAtendimento",
    "OrquestradorChatProtocol",
    "PreparoAtendimento",
    "ProvedorConsultas",
    "SubpedidoRoteamento",
]
