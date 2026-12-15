"""Container explícito de dependências da aplicação (ADR-008 Fatia 4)."""
from __future__ import annotations

from collections.abc import Callable
import logging
from typing import Any, cast

from epidemai.consultas.contratos import OrquestradorConsultas
from epidemai.core.config import settings
from epidemai.rag.contratos import PesquisadorWeb, PipelineDocumental
from epidemai.rag.deepsearch import deepsearch
from epidemai.rag.geracao.llm_client import LlmClient
from epidemai.rag.pipeline import pipeline

from .contratos import DecisorRota, ProvedorConsultas
from .orquestrador_chat import OrquestradorChat, ProvedorConsultasConfig
from .roteador_nlu import RoteadorHibridoNLU


class _ProvedorConsultasCallable:
    """Adapta um callback simples de resolução de serviço para ``ProvedorConsultas``."""

    def __init__(self, obter_fn: Callable[[], OrquestradorConsultas | None]) -> None:
        self._obter_fn = obter_fn

    def obter(self) -> OrquestradorConsultas | None:
        return self._obter_fn()


def _obter_servico_nlu_padrao() -> Any:
    from epidemai.nlu.fabrica import obter_servico_nlu

    return obter_servico_nlu()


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
        decisor: DecisorRota | None = None,
        decisor_ativo: Callable[[], bool] | None = None,
    ) -> None:
        self.obter_settings = obter_settings
        self.obter_pipeline = obter_pipeline
        self.obter_deepsearch = obter_deepsearch
        self.provedor_consultas = provedor_consultas
        self.orquestrador_chat = (
            orquestrador_chat
            if orquestrador_chat is not None
            else OrquestradorChat(
                obter_pipeline,
                provedor_consultas,
                decisor=decisor,
                decisor_ativo=decisor_ativo,
            )
        )

    @classmethod
    def padrao(
        cls,
        *,
        obter_settings: Callable[[], Any] | None = None,
        obter_pipeline: Callable[[], PipelineDocumental] | None = None,
        obter_deepsearch: Callable[[], PesquisadorWeb] | None = None,
        provedor_consultas: ProvedorConsultas | None = None,
        obter_consultas: Callable[[], OrquestradorConsultas | None] | None = None,
        obter_nlu: Callable[[], Any] | None = None,
    ) -> ContainerApp:
        """Instancia a composição padrão apoiada em ``epidemai.core.config.settings``."""
        fn_settings = obter_settings or (lambda: settings)
        fn_pipeline = obter_pipeline or pipeline
        fn_deepsearch = obter_deepsearch or deepsearch
        fn_nlu = obter_nlu or _obter_servico_nlu_padrao

        def _obter_embedding_compartilhado() -> Any:
            pipe = fn_pipeline()
            obter = getattr(pipe, "obter_modelo_embedding", None)
            return obter() if callable(obter) else None

        if provedor_consultas is not None:
            provedor = provedor_consultas
        elif obter_consultas is not None:
            provedor = _ProvedorConsultasCallable(obter_consultas)
        else:
            provedor = ProvedorConsultasConfig(
                fn_settings,
                lambda cfg: LlmClient(cfg),
                obter_modelo_embedding=_obter_embedding_compartilhado,
            )
        return cls(
            obter_settings=fn_settings,
            obter_pipeline=fn_pipeline,
            obter_deepsearch=fn_deepsearch,
            provedor_consultas=provedor,
            decisor=RoteadorHibridoNLU(
                fn_nlu,
                provedor_consultas=provedor,
                multi_ativo=lambda: bool(getattr(fn_settings(), "nlu_multi_ativo", False)),
            ),
            decisor_ativo=lambda: bool(getattr(fn_settings(), "nlu_ativo", False)),
        )

    def preparar_deepsearch(self) -> tuple[PesquisadorWeb, float]:
        """Valida disponibilidade do SearXNG e retorna ``(serviço, timeout_s)``."""
        servico = self.obter_deepsearch()
        cfg = getattr(servico, "cfg", None) or self.obter_settings()
        return servico, float(getattr(cfg, "deepsearch_timeout", 60.0))

    def status(self) -> dict[str, Any]:
        """Retorna o estado operacional consolidado do pipeline documental."""
        return cast(dict[str, Any], self.obter_pipeline().status())

    def iniciar_ciclo(self, logger: logging.Logger) -> None:
        """Executa o registro inicial de estado e aquecimento opcional no boot."""
        pipe = self.obter_pipeline()
        logger.info("índice carregado=%s erro=%s", pipe.indice_ok, pipe.erro_indice)
        cfg = getattr(pipe, "cfg", None) or self.obter_settings()
        logger.info(
            "LLM %s | embedding %s",
            cfg.llm_url,
            cfg.embedding_model,
        )
        if cfg.warmup_boot and pipe.indice_ok:
            try:
                logger.info("warmup: %s", pipe.warmup())
            except Exception as exc:  # noqa: BLE001
                logger.warning("warmup falhou (o 1º request paga o custo): %s", exc)
