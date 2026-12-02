"""Casos de uso de roteamento e orquestração do atendimento (ADR-008 Fatia 4)."""
from __future__ import annotations

from collections.abc import Callable, Iterator
import hashlib
from pathlib import Path
import threading
from typing import Any, cast

from epidemai.consultas import orquestrador as orquestrador_mod
from epidemai.consultas.catalogo import Catalogo
from epidemai.consultas.contratos import OrquestradorConsultas
from epidemai.consultas.planejador_encoder import PlanejadorEncoder
from epidemai.rag.contratos import PipelineDocumental

from .contratos import (
    DecisaoRoteamento,
    DecisorRota,
    PreparoAtendimento,
    ProvedorConsultas,
)

_LIMITE_CATALOGO_BYTES = 256 * 1024


class ConfiguracaoConsultasIndisponivel(RuntimeError):
    """Falha ao carregar ou validar o manifesto público de consultas externas."""


class ConsultasIndisponiveis(RuntimeError):
    """Falha durante o planejamento ou execução do serviço de consultas."""


class RoteamentoNluIndisponivel(RuntimeError):
    """Falha durante a inferência ou despacho do roteador NLU."""


class IndiceRagIndisponivel(RuntimeError):
    """O índice documental RAG não está disponível para recuperação."""

    def __init__(self, erro_indice: str | None = None) -> None:
        self.erro_indice = erro_indice
        super().__init__(erro_indice or "índice RAG indisponível")


class ProvedorConsultasConfig:
    """Mantém uma instância do orquestrador de consultas por configuração ativa."""

    def __init__(
        self,
        obter_settings: Callable[[], Any],
        criar_llm: Callable[[Any], Any],
        criar_servico: Callable[[Catalogo, Any], OrquestradorConsultas] | None = None,
    ) -> None:
        self._obter_settings = obter_settings
        self._criar_llm = criar_llm
        self._criar_servico = criar_servico
        self._lock = threading.Lock()
        self.chave: tuple[Any, ...] | None = None
        self.servico: OrquestradorConsultas | None = None

    def resetar(self) -> None:
        """Invalida o cache local para forçar revalidação do manifesto."""
        with self._lock:
            self.chave = None
            self.servico = None

    def obter(self) -> OrquestradorConsultas:
        """Retorna o serviço correspondente à configuração atual ou falha de forma fechada."""
        with self._lock:
            try:
                cfg = self._obter_settings()
                path = cfg.capacidades_path
                conteudo = b""
                if path is not None:
                    caminho = Path(path) if isinstance(path, str) else path
                    with caminho.open("rb") as arquivo:
                        conteudo = arquivo.read(_LIMITE_CATALOGO_BYTES + 1)
                    if len(conteudo) > _LIMITE_CATALOGO_BYTES:
                        raise ValueError("catálogo excede limite")
                modo_planejador = getattr(cfg, "planejador_modo", "llm")
                modelo_encoder = getattr(
                    cfg, "planejador_encoder_modelo", "fastino/gliner2-multi-v1"
                )
                chave: tuple[Any, ...] = (
                    str(path),
                    hashlib.sha256(conteudo).digest(),
                    tuple((k, repr(v)) for k, v in vars(cfg).items() if k.startswith("llm_")),
                    (modo_planejador, modelo_encoder),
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
                                cfg, "embedding_model", "hotchpotch/bekko-embedding-v1-a25m"
                            ),
                        )
                        self.servico = orquestrador_mod.ServicoConsultas(
                            catalogo, planejador=planejador
                        )
                    else:
                        llm = self._criar_llm(cfg)
                        fabrica = (
                            self._criar_servico
                            if self._criar_servico is not None
                            else orquestrador_mod.ServicoConsultas
                        )
                        self.servico = fabrica(catalogo, llm)
                    self.chave = chave
                return self.servico
            except Exception as exc:
                self.servico = None
                self.chave = None
                raise ConfiguracaoConsultasIndisponivel(
                    "configuração de consultas indisponível"
                ) from exc


def eventos_consulta_stream(
    resultado: dict[str, Any],
    *,
    latencia_total_s: float | None = None,
) -> Iterator[dict[str, Any]]:
    """Converte um envelope de consulta síncrona nos eventos SSE equivalentes."""
    dados = dict(resultado)
    if latencia_total_s is not None:
        dados["latencia_total_s"] = latencia_total_s
    fontes = dados.get("fontes", [])
    yield {"tipo": "inicio", "fontes": fontes, "n_hits": len(fontes)}
    if dados.get("resposta"):
        yield {"tipo": "delta", "texto": dados["resposta"]}
    yield {**dados, "tipo": "fim"}


class OrquestradorChat:
    """Coordena o roteamento consulta externa <-> RAG documental."""

    def __init__(
        self,
        obter_pipeline: Callable[[], PipelineDocumental],
        provedor_consultas: ProvedorConsultas,
        *,
        decisor: DecisorRota | None = None,
        decisor_ativo: Callable[[], bool] | None = None,
    ) -> None:
        self._obter_pipeline = obter_pipeline
        self._provedor_consultas = provedor_consultas
        self._decisor = decisor
        self._decisor_ativo = decisor_ativo

    def _deve_usar_decisor(self) -> bool:
        return self._decisor is not None and (
            self._decisor_ativo is None or bool(self._decisor_ativo())
        )

    def _decidir_rota(
        self,
        pergunta: str,
        historico: list[dict[str, Any]],
    ) -> DecisaoRoteamento:
        assert self._decisor is not None
        try:
            decisao = self._decisor.decidir(pergunta, historico)
            if isinstance(decisao, DecisaoRoteamento):
                return decisao
            return DecisaoRoteamento(modo=decisao)
        except ConfiguracaoConsultasIndisponivel:
            raise
        except Exception as exc:
            raise RoteamentoNluIndisponivel("serviço NLU indisponível") from exc

    def _tentar_consulta_analitica(
        self,
        pergunta: str,
        historico: list[dict[str, Any]],
    ) -> dict[str, Any]:
        try:
            servico = self._provedor_consultas.obter()
            if servico is None:
                return {
                    "resposta": "Não há operações analíticas disponíveis no catálogo configurado.",
                    "selo": "SEM_RESPOSTA",
                    "fontes": [],
                    "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                    "rota": "NAO_RESPONDIVEL",
                    "motivo": "catalog_empty",
                }
            if hasattr(servico, "responder_analitico"):
                return cast(dict[str, Any], servico.responder_analitico(pergunta, historico))
            resultado = servico.responder(pergunta, historico, confirmacao=None)
            if resultado is None:
                return {
                    "resposta": "Não foi possível concluir a consulta. Esclareça o pedido.",
                    "selo": "SEM_RESPOSTA",
                    "fontes": [],
                    "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                    "rota": "CLARIFICAR",
                    "motivo": "clarification_required",
                }
            return cast(dict[str, Any], resultado)
        except ConfiguracaoConsultasIndisponivel:
            raise
        except Exception as exc:
            raise ConsultasIndisponiveis("serviço de consultas indisponível") from exc

    def _tentar_consulta(
        self,
        pergunta: str,
        historico: list[dict[str, Any]],
        confirmacao_consulta: str | None,
    ) -> dict[str, Any] | None:
        try:
            servico = self._provedor_consultas.obter()
            if servico is None:
                return None
            return cast(
                dict[str, Any] | None,
                servico.responder(pergunta, historico, confirmacao=confirmacao_consulta),
            )
        except ConfiguracaoConsultasIndisponivel:
            raise
        except Exception as exc:
            raise ConsultasIndisponiveis("serviço de consultas indisponível") from exc

    def preparar(
        self,
        pergunta: str,
        historico: list[dict[str, Any]],
        *,
        tem_imagem: bool,
        confirmacao_consulta: str | None = None,
        permitir_consultas: bool = True,
    ) -> PreparoAtendimento:
        """Resolve se a requisição vai para consultas externas, resposta direta ou RAG."""
        telemetria_nlu: dict[str, Any] | None = None
        if permitir_consultas and not tem_imagem:
            if confirmacao_consulta is not None:
                resultado = self._tentar_consulta(pergunta, historico, confirmacao_consulta)
                if resultado is not None:
                    return PreparoAtendimento(modo="consulta", resposta_consulta=dict(resultado))
            elif self._deve_usar_decisor():
                decisao = self._decidir_rota(pergunta, historico)
                telemetria_nlu = decisao.telemetria_nlu
                if decisao.modo == "resposta_direta":
                    return PreparoAtendimento(
                        modo="resposta_direta",
                        resposta_direta=dict(decisao.resposta_direta or {}),
                        telemetria_nlu=telemetria_nlu,
                    )
                if decisao.modo == "consulta":
                    resultado = self._tentar_consulta_analitica(pergunta, historico)
                    return PreparoAtendimento(
                        modo="consulta",
                        resposta_consulta=dict(resultado),
                        telemetria_nlu=telemetria_nlu,
                    )
            else:
                resultado = self._tentar_consulta(pergunta, historico, None)
                if resultado is not None:
                    return PreparoAtendimento(modo="consulta", resposta_consulta=dict(resultado))
        pipe = self._obter_pipeline()
        if not pipe.indice_ok:
            raise IndiceRagIndisponivel(pipe.erro_indice)
        return PreparoAtendimento(modo="rag", pipeline=pipe, telemetria_nlu=telemetria_nlu)

    def responder(
        self,
        preparo: PreparoAtendimento,
        pergunta: str,
        historico: list[dict[str, Any]],
        *,
        midia: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Executa a resposta síncrona correspondente ao preparo selecionado."""
        if preparo.modo == "consulta":
            return dict(preparo.resposta_consulta or {})
        if preparo.modo == "resposta_direta":
            return dict(preparo.resposta_direta or {})
        pipe = preparo.pipeline if preparo.pipeline is not None else self._obter_pipeline()
        return cast(dict[str, Any], pipe.responder(pergunta, historico, midia=midia))

    def responder_stream(
        self,
        preparo: PreparoAtendimento,
        pergunta: str,
        historico: list[dict[str, Any]],
        *,
        midia: dict[str, Any] | None = None,
        latencia_consulta_s: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Executa o stream de eventos correspondente ao preparo selecionado."""
        if preparo.modo == "consulta":
            return eventos_consulta_stream(
                preparo.resposta_consulta or {},
                latencia_total_s=latencia_consulta_s,
            )
        if preparo.modo == "resposta_direta":
            return eventos_consulta_stream(
                preparo.resposta_direta or {},
                latencia_total_s=latencia_consulta_s,
            )
        pipe = preparo.pipeline if preparo.pipeline is not None else self._obter_pipeline()
        return cast(Iterator[dict[str, Any]], pipe.responder_stream(pergunta, historico, midia=midia))

    def buscar(
        self,
        preparo: PreparoAtendimento,
        pergunta: str,
        historico: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Executa busca documental pura sem inferência LLM."""
        pipe = preparo.pipeline if preparo.pipeline is not None else self._obter_pipeline()
        return cast(dict[str, Any], pipe.buscar(pergunta, historico))
