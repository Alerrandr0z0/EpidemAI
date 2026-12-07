"""Casos de uso de roteamento e orquestração do atendimento (ADR-008 Fatia 4)."""
from __future__ import annotations

from collections.abc import Callable, Iterator
import hashlib
import json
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
    SubpedidoRoteamento,
)

_LIMITE_CATALOGO_BYTES = 256 * 1024
_MSG_FORA_ESCOPO_SUB = (
    "Fora do escopo de vigilância epidemiológica atendido pelo EpidemAI."
)
_MSG_EPISTEMICO_SUB = (
    "Informação estruturalmente indisponível ou envolve dados individuais/futuros não observáveis."
)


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
        obter_modelo_embedding: Callable[[], Any] | None = None,
    ) -> None:
        self._obter_settings = obter_settings
        self._criar_llm = criar_llm
        self._criar_servico = criar_servico
        self._obter_modelo_embedding = obter_modelo_embedding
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
                    (modo_planejador, modelo_encoder, getattr(cfg, "embedding_model", "")),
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
                            obter_modelo_embedding=self._obter_modelo_embedding,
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


def _ordenar_subpedidos(
    subpedidos: tuple[SubpedidoRoteamento, ...],
) -> list[SubpedidoRoteamento]:
    pendentes = list(subpedidos)
    ordenados: list[SubpedidoRoteamento] = []
    resolvidos: set[str] = set()
    ids_presentes = {s.id for s in subpedidos}
    while pendentes:
        pronto = next(
            (
                s
                for s in pendentes
                if all((d in resolvidos) or (d not in ids_presentes) for d in s.depende_de)
            ),
            pendentes[0],
        )
        pendentes.remove(pronto)
        ordenados.append(pronto)
        resolvidos.add(pronto.id)
    return ordenados


def _resumir_subresposta(res: dict[str, Any]) -> str:
    rc = res.get("resultado_consulta")
    if isinstance(rc, dict):
        args_txt = json.dumps(rc.get("argumentos", {}), ensure_ascii=False)
        return (
            f"{rc.get('rotulo')}: **{rc.get('valor')} {rc.get('unidade')}** "
            f"(parâmetros: `{args_txt}`)."
        )
    return str(res.get("resposta", "")).strip() or "Sem resposta disponível."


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
            resp = cast(
                dict[str, Any] | None,
                servico.responder(pergunta, historico, confirmacao=confirmacao_consulta),
            )
            return resp
        except ConfiguracaoConsultasIndisponivel:
            raise
        except Exception as exc:
            raise ConsultasIndisponiveis("serviço de consultas indisponível") from exc

    def _executar_subpedido_analitico(
        self,
        servico: Any,
        texto: str,
        *,
        verificar_clarificar: bool,
    ) -> dict[str, Any]:
        if servico is None:
            return {
                "resposta": "Não há operações analíticas disponíveis no catálogo configurado.",
                "selo": "SEM_RESPOSTA",
                "fontes": [],
                "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                "rota": "NAO_RESPONDIVEL",
                "motivo": "catalog_empty",
            }
        if verificar_clarificar:
            if hasattr(servico, "avaliar_consulta"):
                av = servico.avaliar_consulta(texto, [])
                if av.acao == "nao_suportado" and av.resposta is not None:
                    return cast(dict[str, Any], av.resposta)
                if not av.pronta or av.resposta is None:
                    return {
                        "resposta": "Não foi possível concluir este subpedido. Esclareça ou informe o recorte.",
                        "selo": "SEM_RESPOSTA",
                        "fontes": [],
                        "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                        "rota": "CLARIFICAR",
                        "motivo": "clarification_required",
                    }
                return cast(dict[str, Any], av.resposta)
            if hasattr(servico, "verificar_fora_catalogo"):
                fora = servico.verificar_fora_catalogo(texto)
                if fora is not None:
                    return cast(dict[str, Any], fora)
            if hasattr(servico, "verificar_consulta_pronta") and not servico.verificar_consulta_pronta(
                texto
            ):
                return {
                    "resposta": "Não foi possível concluir este subpedido. Esclareça ou informe o recorte.",
                    "selo": "SEM_RESPOSTA",
                    "fontes": [],
                    "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                    "rota": "CLARIFICAR",
                    "motivo": "clarification_required",
                }
        resp = (
            cast(dict[str, Any], servico.responder_analitico(texto, []))
            if hasattr(servico, "responder_analitico")
            else cast(dict[str, Any] | None, servico.responder(texto, [], confirmacao=None))
        )
        if resp is None:
            return {
                "resposta": "Não foi possível concluir este subpedido. Esclareça o pedido.",
                "selo": "SEM_RESPOSTA",
                "fontes": [],
                "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                "rota": "CLARIFICAR",
                "motivo": "clarification_required",
            }
        return resp

    def _executar_multi(
        self,
        subpedidos: tuple[SubpedidoRoteamento, ...],
    ) -> dict[str, Any]:
        ordenados = _ordenar_subpedidos(subpedidos)
        precisa_consultas = any(s.decisao in ("executar", "clarificar") for s in ordenados)
        servico = self._provedor_consultas.obter() if precisa_consultas else None
        pipe: PipelineDocumental | None = None

        secoes: list[str] = []
        resultados_consultas: list[dict[str, Any]] = []
        propostas: list[dict[str, Any]] = []
        fontes: list[Any] = []
        rotas_recusa: list[tuple[str, str]] = []
        por_id: dict[str, dict[str, Any]] = {}
        documentais_ok = 0

        for idx, sub in enumerate(ordenados, 1):
            if sub.decisao == "fora_escopo":
                res: dict[str, Any] = {
                    "resposta": _MSG_FORA_ESCOPO_SUB,
                    "selo": "SEM_RESPOSTA",
                    "fontes": [],
                    "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                    "rota": "FORA_ESCOPO",
                    "motivo": "out_of_scope",
                }
            elif sub.decisao == "nao_respondível":
                res = {
                    "resposta": _MSG_EPISTEMICO_SUB,
                    "selo": "SEM_RESPOSTA",
                    "fontes": [],
                    "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                    "rota": "NAO_RESPONDIVEL",
                    "motivo": "epistemic_unanswerable",
                }
            elif sub.decisao == "documental":
                if pipe is None:
                    pipe = self._obter_pipeline()
                    if not pipe.indice_ok:
                        raise IndiceRagIndisponivel(pipe.erro_indice)
                res = dict(pipe.responder(sub.texto, []))
                if res.get("selo") != "SEM_RESPOSTA":
                    documentais_ok += 1
            else:
                if any(por_id.get(dep, {}).get("selo") == "SEM_RESPOSTA" for dep in sub.depende_de):
                    res = {
                        "resposta": "Não foi possível resolver este item porque a parte anterior não foi atendida.",
                        "selo": "SEM_RESPOSTA",
                        "fontes": [],
                        "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                        "rota": "CLARIFICAR",
                        "motivo": "clarification_required",
                    }
                else:
                    try:
                        res = self._executar_subpedido_analitico(
                            servico,
                            sub.texto,
                            verificar_clarificar=(sub.decisao == "clarificar"),
                        )
                        if res.get("rota") == "CLARIFICAR" and sub.depende_de:
                            args_pai = next(
                                (
                                    por_id[d]["resultado_consulta"]["argumentos"]
                                    for d in sub.depende_de
                                    if isinstance(por_id.get(d, {}).get("resultado_consulta"), dict)
                                ),
                                None,
                            )
                            if isinstance(args_pai, dict) and args_pai:
                                contexto_args = ", ".join(f"{k}: {v}" for k, v in args_pai.items())
                                res = self._executar_subpedido_analitico(
                                    servico,
                                    f"{sub.texto} ({contexto_args})",
                                    verificar_clarificar=True,
                                )
                    except ConfiguracaoConsultasIndisponivel:
                        raise
                    except Exception as exc:
                        raise ConsultasIndisponiveis("serviço de consultas indisponível") from exc

            por_id[sub.id] = res
            titulo = sub.texto.strip().rstrip("?!.,;:") + "?"
            secoes.append(f"**{idx}. {titulo}**\n{_resumir_subresposta(res)}")
            if isinstance(res.get("resultado_consulta"), dict):
                resultados_consultas.append(res["resultado_consulta"])
            if isinstance(res.get("proposta_consulta"), dict):
                propostas.append(res["proposta_consulta"])
            if res.get("selo") == "SEM_RESPOSTA" and res.get("rota"):
                rotas_recusa.append((str(res["rota"]), str(res.get("motivo") or "")))
            for f in res.get("fontes", ()):
                if f not in fontes:
                    fontes.append(f)

        if len(propostas) > 1:
            return {
                "resposta": "Seu pedido combina múltiplas partes analíticas ou mistas. Por favor, envie uma pergunta por vez.",
                "selo": "SEM_RESPOSTA",
                "fontes": [],
                "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                "rota": "CLARIFICAR",
                "motivo": "multi_component_requires_split",
            }

        if len(propostas) == 1 and not resultados_consultas and documentais_ok == 0:
            unica = por_id[next(iter(por_id))]
            if len(ordenados) == 1:
                return unica

        if resultados_consultas or documentais_ok > 0:
            selo = "DADO_PARCIAL"
            rota = "CONSULTAR" if resultados_consultas else "RAG"
            motivo = "consulta_confirmada" if resultados_consultas else "multi_rag"
        else:
            selo = "SEM_RESPOSTA"
            rota, motivo = rotas_recusa[0] if rotas_recusa else ("CLARIFICAR", "clarification_required")

        saida: dict[str, Any] = {
            "resposta": "\n\n".join(secoes),
            "selo": selo,
            "fontes": fontes,
            "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
            "rota": rota,
            "motivo": motivo,
        }
        if len(propostas) == 1:
            saida["proposta_consulta"] = propostas[0]
            saida["rota"] = "CONFIRMAR"
            saida["motivo"] = "confirmation_required"
        if resultados_consultas:
            saida["resultados_consultas"] = resultados_consultas
        return saida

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
                return PreparoAtendimento(
                    modo="consulta",
                    resposta_consulta={
                        "resposta": "Confirmação inválida ou expirada. Peça uma nova proposta.",
                        "selo": "SEM_RESPOSTA",
                        "fontes": [],
                        "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                        "rota": "CLARIFICAR",
                        "motivo": "confirmation_invalid",
                    },
                )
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
                    resultado = (
                        dict(decisao.resposta_consulta)
                        if decisao.resposta_consulta is not None
                        else self._tentar_consulta_analitica(pergunta, historico)
                    )
                    return PreparoAtendimento(
                        modo="consulta",
                        resposta_consulta=resultado,
                        telemetria_nlu=telemetria_nlu,
                    )
                if decisao.modo == "multi":
                    resultado = self._executar_multi(decisao.subpedidos)
                    return PreparoAtendimento(
                        modo="consulta",
                        resposta_consulta=dict(resultado),
                        telemetria_nlu=telemetria_nlu,
                        subpedidos=decisao.subpedidos,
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
