"""Casos de uso de roteamento e orquestração do atendimento (ADR-008 Fatia 4)."""
from __future__ import annotations

from collections.abc import Callable, Iterator
import json
from typing import Any, cast

from epidemai.consultas.catalogo import Catalogo
from epidemai.consultas.contratos import OrquestradorConsultas
from epidemai.consultas.fabrica import ProvedorConsultasConfig as _ProvedorConsultasConfigBase
from epidemai.core.contratos import criar_envelope_resposta
from epidemai.rag.contratos import PipelineDocumental

from .contratos import (
    DecisaoRoteamento,
    DecisorRota,
    PreparoAtendimento,
    ProvedorConsultas,
    SubpedidoRoteamento,
)

_RECUSAS_SUBPEDIDO: dict[str, tuple[str, str, str]] = {
    "fora_escopo": (
        "Fora do escopo de vigilância epidemiológica atendido pelo EpidemAI.",
        "FORA_ESCOPO",
        "out_of_scope",
    ),
    "nao_respondível": (
        "Informação estruturalmente indisponível ou envolve dados individuais/futuros não observáveis.",
        "NAO_RESPONDIVEL",
        "epistemic_unanswerable",
    ),
}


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


class ProvedorConsultasConfig(_ProvedorConsultasConfigBase):
    """Converte falhas de fábrica em ``ConfiguracaoConsultasIndisponivel``."""

    def __init__(
        self,
        obter_settings: Callable[[], Any],
        criar_llm: Callable[[Any], Any],
        criar_servico: Callable[[Catalogo, Any], OrquestradorConsultas] | None = None,
        obter_modelo_embedding: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(
            obter_settings,
            criar_llm,
            criar_servico=criar_servico,
            obter_modelo_embedding=obter_modelo_embedding,
            erro_indisponivel=ConfiguracaoConsultasIndisponivel,
        )


def _envelope_sem_resposta(resposta: str, rota: str, motivo: str) -> dict[str, Any]:
    return cast(
        dict[str, Any],
        criar_envelope_resposta(resposta, selo="SEM_RESPOSTA", rota=rota, motivo=motivo),
    )


def _chamar_pipeline(
    metodo: Callable[..., Any],
    pergunta: str,
    historico: list[dict[str, Any]],
    *,
    midia: dict[str, Any] | None,
    ignorar_cache: bool,
) -> Any:
    if not ignorar_cache:
        return metodo(pergunta, historico, midia=midia)
    kwargs: dict[str, Any] = {"midia": midia, "ignorar_cache": True}
    return metodo(pergunta, historico, **kwargs)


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
    if isinstance(rc, dict) and not isinstance(rc.get("valor"), (list, dict)):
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
            return decisao if isinstance(decisao, DecisaoRoteamento) else DecisaoRoteamento(modo=decisao)
        except ConfiguracaoConsultasIndisponivel:
            raise
        except Exception as exc:
            raise RoteamentoNluIndisponivel("serviço NLU indisponível") from exc

    def _obter_servico_consultas(self) -> Any:
        try:
            return self._provedor_consultas.obter()
        except ConfiguracaoConsultasIndisponivel:
            raise
        except Exception as exc:
            raise ConsultasIndisponiveis("serviço de consultas indisponível") from exc

    def _tentar_consulta_analitica(
        self,
        pergunta: str,
        historico: list[dict[str, Any]],
    ) -> dict[str, Any]:
        servico = self._obter_servico_consultas()
        if servico is None:
            return _envelope_sem_resposta(
                "Não há operações analíticas disponíveis no catálogo configurado.",
                "NAO_RESPONDIVEL",
                "catalog_empty",
            )
        try:
            return cast(dict[str, Any], servico.responder_analitico(pergunta, historico))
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
        servico = self._obter_servico_consultas()
        if servico is None:
            return None
        try:
            return cast(
                dict[str, Any] | None,
                servico.responder(pergunta, historico, confirmacao=confirmacao_consulta),
            )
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
            return _envelope_sem_resposta(
                "Não há operações analíticas disponíveis no catálogo configurado.",
                "NAO_RESPONDIVEL",
                "catalog_empty",
            )
        if not verificar_clarificar:
            return cast(dict[str, Any], servico.responder_analitico(texto, []))
        av = servico.avaliar_consulta(texto, [])
        if av.acao == "nao_suportado" and av.resposta is not None:
            return cast(dict[str, Any], av.resposta)
        if not av.pronta or av.resposta is None:
            return _envelope_sem_resposta(
                "Não foi possível concluir este subpedido. Esclareça ou informe o recorte.",
                "CLARIFICAR",
                "clarification_required",
            )
        return cast(dict[str, Any], av.resposta)

    def _tentar_plano_composto(
        self,
        servico: Any,
        ordenados: list[SubpedidoRoteamento],
    ) -> dict[str, Any] | None:
        if (
            servico is None
            or len(ordenados) < 2
            or not all(s.decisao in ("executar", "clarificar") for s in ordenados)
        ):
            return None
        planejados: list[dict[str, Any]] = []
        for sub in ordenados:
            plano = servico.planejar_subpedido(sub.texto)
            if plano.acao != "consultar" or not plano.operacao:
                return None
            planejados.append(
                {
                    "id": sub.id,
                    "titulo": sub.texto,
                    "operacao": plano.operacao,
                    "argumentos": dict(plano.argumentos),
                    "depende_de": list(sub.depende_de),
                }
            )
        return cast(dict[str, Any], servico.propor_plano_composto(planejados))

    def _executar_multi(
        self,
        subpedidos: tuple[SubpedidoRoteamento, ...],
    ) -> dict[str, Any]:
        ordenados = _ordenar_subpedidos(subpedidos)
        precisa_consultas = any(s.decisao in ("executar", "clarificar") for s in ordenados)
        servico = self._obter_servico_consultas() if precisa_consultas else None
        plano_composto = self._tentar_plano_composto(servico, ordenados)
        if plano_composto is not None:
            return plano_composto

        pipe: PipelineDocumental | None = None
        secoes: list[str] = []
        resultados_consultas: list[dict[str, Any]] = []
        propostas: list[dict[str, Any]] = []
        fontes: list[Any] = []
        rotas_recusa: list[tuple[str, str]] = []
        por_id: dict[str, dict[str, Any]] = {}
        documentais_ok = 0

        for idx, sub in enumerate(ordenados, 1):
            if sub.decisao in _RECUSAS_SUBPEDIDO:
                res = _envelope_sem_resposta(*_RECUSAS_SUBPEDIDO[sub.decisao])
            elif sub.decisao == "documental":
                if pipe is None:
                    pipe = self._obter_pipeline()
                    if not pipe.indice_ok:
                        raise IndiceRagIndisponivel(pipe.erro_indice)
                res = dict(pipe.responder(sub.texto, []))
                if res.get("selo") != "SEM_RESPOSTA":
                    documentais_ok += 1
            elif any(por_id.get(dep, {}).get("selo") == "SEM_RESPOSTA" for dep in sub.depende_de):
                res = _envelope_sem_resposta(
                    "Não foi possível resolver este item porque a parte anterior não foi atendida.",
                    "CLARIFICAR",
                    "clarification_required",
                )
            else:
                try:
                    res = self._executar_subpedido_analitico(
                        servico,
                        sub.texto,
                        verificar_clarificar=(sub.decisao == "clarificar"),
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
            for fonte in res.get("fontes", ()):
                if fonte not in fontes:
                    fontes.append(fonte)

        if len(propostas) > 1:
            return _envelope_sem_resposta(
                "Seu pedido combina múltiplas partes analíticas ou mistas. Por favor, envie uma pergunta por vez.",
                "CLARIFICAR",
                "multi_component_requires_split",
            )
        if len(propostas) == 1 and not resultados_consultas and documentais_ok == 0 and len(ordenados) == 1:
            return por_id[next(iter(por_id))]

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
        if not permitir_consultas or tem_imagem:
            return self._preparar_rag(telemetria_nlu=None)

        if confirmacao_consulta is not None:
            resultado = self._tentar_consulta(pergunta, historico, confirmacao_consulta)
            resposta_conf = (
                dict(resultado)
                if resultado is not None
                else _envelope_sem_resposta(
                    "Confirmação inválida ou expirada. Peça uma nova proposta.",
                    "CLARIFICAR",
                    "confirmation_invalid",
                )
            )
            return PreparoAtendimento(modo="consulta", resposta_consulta=resposta_conf)

        if not self._deve_usar_decisor():
            resultado = self._tentar_consulta(pergunta, historico, None)
            if resultado is not None:
                return PreparoAtendimento(modo="consulta", resposta_consulta=dict(resultado))
            return self._preparar_rag(telemetria_nlu=None)

        decisao = self._decidir_rota(pergunta, historico)
        tlm = decisao.telemetria_nlu
        if decisao.modo == "resposta_direta":
            return PreparoAtendimento(
                modo="resposta_direta",
                resposta_direta=dict(decisao.resposta_direta or {}),
                telemetria_nlu=tlm,
            )
        if decisao.modo == "consulta":
            resultado_cons = (
                dict(decisao.resposta_consulta)
                if decisao.resposta_consulta is not None
                else self._tentar_consulta_analitica(pergunta, historico)
            )
            return PreparoAtendimento(
                modo="consulta",
                resposta_consulta=resultado_cons,
                telemetria_nlu=tlm,
            )
        if decisao.modo == "multi":
            return PreparoAtendimento(
                modo="consulta",
                resposta_consulta=dict(self._executar_multi(decisao.subpedidos)),
                telemetria_nlu=tlm,
                subpedidos=decisao.subpedidos,
            )
        return self._preparar_rag(telemetria_nlu=tlm)

    def _preparar_rag(self, *, telemetria_nlu: dict[str, Any] | None) -> PreparoAtendimento:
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
        ignorar_cache: bool = False,
    ) -> dict[str, Any]:
        """Executa a resposta síncrona correspondente ao preparo selecionado."""
        if preparo.modo == "consulta":
            return dict(preparo.resposta_consulta or {})
        if preparo.modo == "resposta_direta":
            return dict(preparo.resposta_direta or {})
        pipe = preparo.pipeline if preparo.pipeline is not None else self._obter_pipeline()
        return cast(
            dict[str, Any],
            _chamar_pipeline(
                pipe.responder, pergunta, historico, midia=midia, ignorar_cache=ignorar_cache
            ),
        )

    def responder_stream(
        self,
        preparo: PreparoAtendimento,
        pergunta: str,
        historico: list[dict[str, Any]],
        *,
        midia: dict[str, Any] | None = None,
        latencia_consulta_s: float | None = None,
        ignorar_cache: bool = False,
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
        return cast(
            Iterator[dict[str, Any]],
            _chamar_pipeline(
                pipe.responder_stream,
                pergunta,
                historico,
                midia=midia,
                ignorar_cache=ignorar_cache,
            ),
        )

    def buscar(
        self,
        preparo: PreparoAtendimento,
        pergunta: str,
        historico: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Executa busca documental pura sem inferência LLM."""
        pipe = preparo.pipeline if preparo.pipeline is not None else self._obter_pipeline()
        return cast(dict[str, Any], pipe.buscar(pergunta, historico))
