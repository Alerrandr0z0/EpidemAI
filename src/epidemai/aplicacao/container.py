"""Container explícito de dependências da aplicação (ADR-008 Fatia 4)."""
from __future__ import annotations

from collections.abc import Callable
import logging
from typing import Any, cast

from epidemai.core.config import settings
from epidemai.rag.contratos import PesquisadorWeb, PipelineDocumental
from epidemai.rag.deepsearch import deepsearch
from epidemai.rag.geracao.llm_client import LlmClient
from epidemai.rag.pipeline import pipeline

from .contratos import ProvedorConsultas
from .orquestrador_chat import OrquestradorChat, ProvedorConsultasConfig


class ContainerApp:
    """Agrupa colaboradores da aplicação sem impor singletons globais aos adaptadores."""

    def __init__(
        self,
        *,
        obter_settings: Callable[[], Any],
        obter_pipeline: Callable[[], PipelineDocumental],
        obter_deepsearch: Callable[[], PesquisadorWeb],
        provedor_consultas: ProvedorConsultas,
        orquestrador_chat: OrquestradorChat | None = None,
    ) -> None:
        self.obter_settings = obter_settings
        self.obter_pipeline = obter_pipeline
        self.obter_deepsearch = obter_deepsearch
        self.provedor_consultas = provedor_consultas
        self.orquestrador_chat = (
            orquestrador_chat
            if orquestrador_chat is not None
            else OrquestradorChat(obter_pipeline, provedor_consultas)
        )

    @classmethod
    def padrao(cls) -> ContainerApp:
        """Instancia a composição padrão apoiada em ``epidemai.core.config.settings``."""
        provedor = ProvedorConsultasConfig(
            lambda: settings,
            lambda cfg: LlmClient(cfg),
        )
        return cls(
            obter_settings=lambda: settings,
            obter_pipeline=pipeline,
            obter_deepsearch=deepsearch,
            provedor_consultas=provedor,
        )

    def status(self) -> dict[str, Any]:
        """Retorna o estado operacional consolidado do pipeline documental."""
        return cast(dict[str, Any], self.obter_pipeline().status())

    def iniciar_ciclo(self, logger: logging.Logger) -> None:
        """Executa o registro inicial de estado e aquecimento opcional no boot."""
        pipe = self.obter_pipeline()
        logger.info("índice carregado=%s erro=%s", pipe.indice_ok, pipe.erro_indice)
        cfg = getattr(pipe, "cfg", None) or self.obter_settings()
        logger.info(
            "LLM %s | embedding %s | rerank %s",
            cfg.llm_url,
            cfg.embedding_model,
            cfg.rerank_enabled,
        )
        if cfg.warmup_boot and pipe.indice_ok:
            try:
                logger.info("warmup: %s", pipe.warmup())
            except Exception as exc:  # noqa: BLE001
                logger.warning("warmup falhou (o 1º request paga o custo): %s", exc)
