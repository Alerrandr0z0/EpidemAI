"""Contratos estruturais do subsistema RAG e DeepSearch (ADR-008 Fatia 2)."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class RerankerProtocol(Protocol):
    def rerank(self, pergunta: str, candidatos: list[int], k: int) -> list[int]: ...
    def status(self) -> dict[str, object]: ...


@runtime_checkable
class RecuperadorDocumental(Protocol):
    def buscar(
        self,
        pergunta: str,
        top_k: int | None = None,
        topico: str | None = None,
        trace: Any = None,
    ) -> list[Any]: ...
    def reranker_status(self) -> dict[str, object]: ...
    def warmup_reranker(self) -> dict[str, object]: ...
    def fechar(self) -> None: ...


@runtime_checkable
class VerificadorFidelidade(Protocol):
    def verificar(self, resposta: str) -> Any: ...
    def verificar_parcial(self, parcial: str) -> Any: ...


@runtime_checkable
class ClienteLLMProtocol(Protocol):
    def disponivel(self, timeout: float = 5.0) -> bool: ...
    def chat(
        self,
        mensagens: list[dict[str, Any]],
        max_tokens: int = ...,
        *,
        deadline: float | None = None,
    ) -> str: ...
    def chat_stream(
        self,
        mensagens: list[dict[str, Any]],
        max_tokens: int = ...,
        *,
        deadline: float | None = None,
    ) -> Iterator[str]: ...


@runtime_checkable
class PipelineDocumental(Protocol):
    indice_ok: bool
    erro_indice: str | None

    def status(self) -> dict[str, Any]: ...
    def warmup(self) -> dict[str, Any]: ...
    def buscar(
        self, pergunta: str, historico: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]: ...
    def responder(
        self,
        pergunta: str,
        historico: list[dict[str, Any]] | None = None,
        midia: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...
    def responder_stream(
        self,
        pergunta: str,
        historico: list[dict[str, Any]] | None = None,
        midia: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]: ...


@runtime_checkable
class PesquisadorWeb(Protocol):
    def disponivel(self, timeout: float = 2.0) -> tuple[bool, str]: ...
    def pesquisar(
        self,
        pergunta: str,
        instructions: str = ...,
        *,
        deadline: float | None = None,
    ) -> dict[str, Any]: ...
    def pesquisar_stream(
        self,
        pergunta: str,
        instructions: str = ...,
        *,
        deadline: float | None = None,
    ) -> Iterator[dict[str, Any]]: ...


__all__ = [
    "ClienteLLMProtocol",
    "PesquisadorWeb",
    "PipelineDocumental",
    "RecuperadorDocumental",
    "RerankerProtocol",
    "VerificadorFidelidade",
]
