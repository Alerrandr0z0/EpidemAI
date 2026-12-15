"""Fábrica de instâncias do serviço de consultas externas (ADR-008)."""
from __future__ import annotations

from collections.abc import Callable
import hashlib
from pathlib import Path
import threading
from typing import Any, cast

from .catalogo import MAX_CATALOGO_BYTES, Catalogo
from .contratos import OrquestradorConsultas
from .orquestrador import ServicoConsultas
from .planejador_encoder import PlanejadorEncoder


class ProvedorConsultasConfig:
    """Mantém uma instância do orquestrador de consultas por configuração ativa."""

    def __init__(
        self,
        obter_settings: Callable[[], Any],
        criar_llm: Callable[[Any], Any],
        criar_servico: Callable[[Catalogo, Any], OrquestradorConsultas] | None = None,
        obter_modelo_embedding: Callable[[], Any] | None = None,
        erro_indisponivel: type[Exception] = RuntimeError,
    ) -> None:
        self._obter_settings = obter_settings
        self._criar_llm = criar_llm
        self._criar_servico = criar_servico
        self._obter_modelo_embedding = obter_modelo_embedding
        self._erro_indisponivel = erro_indisponivel
        self._lock = threading.Lock()
        self.chave: tuple[Any, ...] | None = None
        self.servico: OrquestradorConsultas | None = None

    def resetar(self) -> None:
        """Invalida o cache local para forçar revalidação do manifesto."""
        with self._lock:
            self.chave = None
            self.servico = None

    def obter(self) -> OrquestradorConsultas | None:
        """Retorna o serviço correspondente à configuração atual ou falha de forma fechada."""
        with self._lock:
            try:
                cfg = self._obter_settings()
                path = cfg.capacidades_path
                if (
                    path is None
                    and self._criar_servico is None
                    and getattr(cfg, "geracao_modo", "llm") == "qfmds"
                ):
                    self.servico = None
                    self.chave = None
                    return None
                conteudo = b""
                if path is not None:
                    caminho = Path(path) if isinstance(path, str) else path
                    with caminho.open("rb") as arquivo:
                        conteudo = arquivo.read(MAX_CATALOGO_BYTES + 1)
                    if len(conteudo) > MAX_CATALOGO_BYTES:
                        raise ValueError("catálogo excede limite")
                modo_planejador = getattr(cfg, "planejador_modo", "llm")
                modelo_encoder = getattr(
                    cfg, "planejador_encoder_modelo", "fastino/gliner2-multi-v1"
                )
                openvino_xml = getattr(cfg, "planejador_encoder_openvino_xml", None)
                auto_confirmar = bool(getattr(cfg, "consulta_auto_confirmar", False))
                chave: tuple[Any, ...] = (
                    str(path),
                    hashlib.sha256(conteudo).digest(),
                    tuple((k, repr(v)) for k, v in vars(cfg).items() if k.startswith("llm_")),
                    (
                        modo_planejador,
                        modelo_encoder,
                        getattr(cfg, "embedding_model", ""),
                        str(openvino_xml),
                        auto_confirmar,
                    ),
                )
                if chave != self.chave or self.servico is None:
                    # Não reutilizar segredo de uma configuração anterior.
                    self.servico = None
                    self.chave = None
                    catalogo = (
                        cast(Catalogo, Catalogo.model_validate_json(conteudo))
                        if path is not None
                        else Catalogo(operacoes=[])
                    )
                    if modo_planejador == "encoder" and self._criar_servico is None:
                        planejador = PlanejadorEncoder(
                            catalogo,
                            modelo_extrator=modelo_encoder,
                            modelo_embedding=getattr(
                                cfg, "embedding_model", "colibri-32k-ov-int8"
                            ),
                            obter_modelo_embedding=self._obter_modelo_embedding,
                            openvino_xml=openvino_xml,
                            embedding_openvino_dir=getattr(cfg, "embedding_openvino_dir", None),
                            torch_threads=getattr(cfg, "torch_threads", 4),
                        )
                        self.servico = ServicoConsultas(
                            catalogo,
                            planejador=planejador,
                            auto_confirmar=auto_confirmar,
                        )
                    else:
                        llm = self._criar_llm(cfg)
                        self.servico = (
                            self._criar_servico(catalogo, llm)
                            if self._criar_servico is not None
                            else ServicoConsultas(
                                catalogo,
                                llm,
                                auto_confirmar=auto_confirmar,
                            )
                        )
                    self.chave = chave
                assert self.servico is not None
                return self.servico
            except Exception as exc:
                self.servico = None
                self.chave = None
                raise self._erro_indisponivel("configuração de consultas indisponível") from exc


__all__ = ["ProvedorConsultasConfig"]
