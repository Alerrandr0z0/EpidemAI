"""Roteador híbrido NLU + Catálogo na camada de aplicação (Caminho B)."""
from __future__ import annotations

from collections.abc import Callable
import logging
import time
from typing import Any, cast

from epidemai.core.contratos import criar_envelope_resposta
from epidemai.nlu.contratos import AnalisadorNLU

from .contratos import (
    DecisaoRoteamento,
    ModoAtendimento,
    ProvedorConsultas,
    SubpedidoRoteamento,
)

_MSG_FORA_ESCOPO = (
    "Esse pedido está fora do escopo de vigilância epidemiológica atendido pelo EpidemAI."
)
_MSG_EPISTEMICO = (
    "Não é possível responder a esse pedido porque a informação exigida é "
    "estruturalmente indisponível ou envolve dados individuais/futuros não observáveis."
)
_MSG_CLARIFICAR = "Não foi possível concluir o pedido com segurança. Esclareça ou reformule."
_MSG_MULTI_ANALITICO = (
    "Seu pedido combina múltiplas partes analíticas ou mistas. "
    "Por favor, envie uma pergunta por vez."
)

_RECUSAS_DIRETAS: dict[str, tuple[str, str, str]] = {
    "fora_escopo": ("FORA_ESCOPO", _MSG_FORA_ESCOPO, "out_of_scope"),
    "nao_respondível": ("NAO_RESPONDIVEL", _MSG_EPISTEMICO, "epistemic_unanswerable"),
}

_LOGGER = logging.getLogger(__name__)
_MOTIVOS_ABSTENCAO = {
    "baixa_confianca": "nlu_low_confidence",
    "energia_ood": "nlu_ood_energy",
    "knn_ood": "nlu_ood_knn",
    "mahalanobis_ood": "nlu_ood_mahalanobis",
}
_MOTIVOS_CHECAR_CATALOGO = frozenset(
    {"baixa_confianca", "energia_ood", "knn_ood", "mahalanobis_ood", "absteve_modelo"}
)

_PREFIXOS_BOILERPLATE_HIST = ("proposta de consulta.", "confirmar consulta")
_MARCADORES_CORTE_HIST = (
    "\nrestrições fixas do provedor:",
    "\nrestricoes fixas do provedor:",
    "\nparâmetros desta consulta:",
    "\nparametros desta consulta:",
    "\nfonte:",
)
_MAX_TURNS_HIST_NLU = 4
_MAX_CHARS_ITEM_HIST_NLU = 160
_MAX_CHARS_TOTAL_HIST_NLU = 360


def _envelope_direto(resposta: str, rota: str, motivo: str) -> dict[str, Any]:
    return cast(
        dict[str, Any],
        criar_envelope_resposta(resposta, selo="SEM_RESPOSTA", rota=rota, motivo=motivo),
    )


def _limpar_item_historico_nlu(conteudo: str) -> str:
    txt = conteudo.strip()
    if not txt:
        return ""
    low = txt.lower()
    if any(low.startswith(pref) for pref in _PREFIXOS_BOILERPLATE_HIST):
        return ""
    for marcador in _MARCADORES_CORTE_HIST:
        pos = low.find(marcador)
        if pos != -1:
            txt = txt[:pos].strip()
            low = txt.lower()
    if "\n|" in txt:
        txt = txt.split("\n|", 1)[0].strip()
    txt = " ".join(txt.split())
    if len(txt) > _MAX_CHARS_ITEM_HIST_NLU:
        txt = txt[: _MAX_CHARS_ITEM_HIST_NLU - 1].rstrip() + "…"
    return txt


def _historico_texto(historico: list[dict[str, Any]]) -> list[str]:
    """Higieniza e limita o histórico (foco em falas do usuário) para o orçamento do NLU."""
    limpos = [
        item
        for m in historico
        if isinstance(m, dict) and m.get("role") != "assistant"
        and (item := _limpar_item_historico_nlu(str(m.get("content", ""))))
    ]
    selecionados: list[str] = []
    acum = 0
    for item in reversed(limpos[-_MAX_TURNS_HIST_NLU:]):
        if selecionados and acum + len(item) > _MAX_CHARS_TOTAL_HIST_NLU:
            break
        selecionados.append(item)
        acum += len(item)
    selecionados.reverse()
    return selecionados


def _telemetria(
    *,
    latencia_ms: float,
    confianca: float,
    aceito: bool,
    n_componentes: int,
    decisao_nlu: str,
    rota_final: str,
    divergencia_nlu_planejador: bool = False,
) -> dict[str, Any]:
    return {
        "nlu_latencia_ms": round(latencia_ms, 2),
        "nlu_confianca": round(confianca, 4),
        "nlu_aceito": aceito,
        "nlu_n_componentes": n_componentes,
        "nlu_decisao": decisao_nlu,
        "nlu_rota_final": rota_final,
        "divergencia_nlu_planejador": bool(divergencia_nlu_planejador),
    }


class RoteadorHibridoNLU:
    """Despacha pedidos usando NLU (intenção/escopo) + guarda leve de catálogo."""

    def __init__(
        self,
        obter_nlu: Callable[[], AnalisadorNLU],
        *,
        provedor_consultas: ProvedorConsultas | None = None,
        multi_ativo: Callable[[], bool] | None = None,
    ) -> None:
        self._obter_nlu = obter_nlu
        self._provedor_consultas = provedor_consultas
        self._multi_ativo = multi_ativo

    def _deve_executar_multi(self) -> bool:
        return self._multi_ativo is not None and bool(self._multi_ativo())

    def _decidir_direto(
        self,
        *,
        modo: ModoAtendimento,
        rota_final: str,
        decisao_nlu: str,
        latencia_ms: float,
        confianca: float,
        aceito: bool,
        n_componentes: int,
        resposta_direta: dict[str, Any] | None = None,
        divergencia_nlu_planejador: bool = False,
    ) -> DecisaoRoteamento:
        return DecisaoRoteamento(
            modo=modo,
            resposta_direta=resposta_direta,
            telemetria_nlu=_telemetria(
                latencia_ms=latencia_ms,
                confianca=confianca,
                aceito=aceito,
                n_componentes=n_componentes,
                decisao_nlu=decisao_nlu,
                rota_final=rota_final,
                divergencia_nlu_planejador=divergencia_nlu_planejador,
            ),
        )

    def _recusa_direta(
        self,
        classe: str,
        *,
        decisao_nlu: str,
        latencia_ms: float,
        confianca: float,
        n_componentes: int,
    ) -> DecisaoRoteamento:
        rota, msg, motivo = _RECUSAS_DIRETAS[classe]
        return self._decidir_direto(
            modo="resposta_direta",
            rota_final=rota,
            decisao_nlu=decisao_nlu,
            latencia_ms=latencia_ms,
            confianca=confianca,
            aceito=True,
            n_componentes=n_componentes,
            resposta_direta=_envelope_direto(msg, rota, motivo),
        )

    def _despachar_multi(
        self,
        componentes: list[Any],
        latencia_ms: float,
        confianca: float,
    ) -> DecisaoRoteamento:
        decisoes = [str(c.decisao) for c in componentes]
        n_comp = len(decisoes)
        if all(d == "documental" for d in decisoes):
            return self._decidir_direto(
                modo="rag",
                rota_final="RAG",
                decisao_nlu="multi",
                latencia_ms=latencia_ms,
                confianca=confianca,
                aceito=True,
                n_componentes=n_comp,
            )
        if self._deve_executar_multi():
            for classe in ("fora_escopo", "nao_respondível"):
                if all(d == classe for d in decisoes):
                    return self._recusa_direta(
                        classe,
                        decisao_nlu="multi",
                        latencia_ms=latencia_ms,
                        confianca=confianca,
                        n_componentes=n_comp,
                    )
            subpedidos = tuple(
                SubpedidoRoteamento(
                    id=str(c.id),
                    texto=str(c.trecho.texto),
                    decisao=str(c.decisao),
                    depende_de=tuple(str(d) for d in c.depende_de),
                )
                for c in componentes
            )
            rota_final = (
                "CONSULTAR"
                if any(d in ("executar", "clarificar") for d in decisoes)
                else "RAG"
            )
            return DecisaoRoteamento(
                modo="multi",
                subpedidos=subpedidos,
                telemetria_nlu=_telemetria(
                    latencia_ms=latencia_ms,
                    confianca=confianca,
                    aceito=True,
                    n_componentes=n_comp,
                    decisao_nlu="multi",
                    rota_final=rota_final,
                ),
            )
        for classe in ("fora_escopo", "nao_respondível"):
            if classe in decisoes:
                return self._recusa_direta(
                    classe,
                    decisao_nlu="multi",
                    latencia_ms=latencia_ms,
                    confianca=confianca,
                    n_componentes=n_comp,
                )
        return self._decidir_direto(
            modo="resposta_direta",
            rota_final="CLARIFICAR",
            decisao_nlu="multi",
            latencia_ms=latencia_ms,
            confianca=confianca,
            aceito=True,
            n_componentes=n_comp,
            resposta_direta=_envelope_direto(
                _MSG_MULTI_ANALITICO, "CLARIFICAR", "multi_component_requires_split"
            ),
        )

    def _despachar_unico(
        self,
        pergunta: str,
        decisao: str,
        latencia_ms: float,
        confianca: float,
    ) -> DecisaoRoteamento:
        if decisao == "documental":
            return self._decidir_direto(
                modo="rag",
                rota_final="RAG",
                decisao_nlu=decisao,
                latencia_ms=latencia_ms,
                confianca=confianca,
                aceito=True,
                n_componentes=1,
            )
        if decisao == "executar":
            return self._decidir_direto(
                modo="consulta",
                rota_final="CONFIRMAR",
                decisao_nlu=decisao,
                latencia_ms=latencia_ms,
                confianca=confianca,
                aceito=True,
                n_componentes=1,
            )
        if decisao in _RECUSAS_DIRETAS:
            return self._recusa_direta(
                decisao,
                decisao_nlu=decisao,
                latencia_ms=latencia_ms,
                confianca=confianca,
                n_componentes=1,
            )
        servico: Any = (
            self._provedor_consultas.obter() if self._provedor_consultas is not None else None
        )
        if servico is not None:
            av = servico.avaliar_consulta(pergunta, [])
            if av.acao == "nao_suportado" and av.resposta is not None:
                return self._decidir_direto(
                    modo="resposta_direta",
                    rota_final="NAO_RESPONDIVEL",
                    decisao_nlu=decisao,
                    latencia_ms=latencia_ms,
                    confianca=confianca,
                    aceito=True,
                    n_componentes=1,
                    resposta_direta=av.resposta,
                )
            if av.pronta and av.resposta is not None:
                _LOGGER.info(
                    "Divergência NLU vs PlanejadorEncoder: decisao_nlu=%s promovida para CONFIRMAR (av.pronta=True)",
                    decisao,
                )
                return DecisaoRoteamento(
                    modo="consulta",
                    resposta_consulta=av.resposta,
                    telemetria_nlu=_telemetria(
                        latencia_ms=latencia_ms,
                        confianca=confianca,
                        aceito=True,
                        n_componentes=1,
                        decisao_nlu=decisao,
                        rota_final="CONFIRMAR",
                        divergencia_nlu_planejador=True,
                    ),
                )
        return self._decidir_direto(
            modo="resposta_direta",
            rota_final="CLARIFICAR",
            decisao_nlu=decisao,
            latencia_ms=latencia_ms,
            confianca=confianca,
            aceito=True,
            n_componentes=1,
            resposta_direta=_envelope_direto(_MSG_CLARIFICAR, "CLARIFICAR", "clarification_required"),
        )

    def _tratar_abstencao(
        self,
        pergunta: str,
        componentes: list[Any],
        esclarecimento: str | None,
        motivo_rot: Any,
        latencia_ms: float,
        confianca: float,
    ) -> DecisaoRoteamento:
        servico: Any = (
            self._provedor_consultas.obter() if self._provedor_consultas is not None else None
        )
        if (
            servico is not None
            and motivo_rot == "baixa_confianca"
            and esclarecimento is None
            and len(componentes) >= 2
            and self._deve_executar_multi()
            and confianca > 0
            and (confianca ** (1.0 / len(componentes))) >= 0.50
        ):
            analiticos = [c for c in componentes if str(c.decisao) in ("executar", "clarificar")]
            if analiticos and all(
                servico.planejar_subpedido(str(c.trecho.texto)).acao == "consultar"
                for c in analiticos
            ):
                _LOGGER.info(
                    "Multi-componente promovido via validação de catálogo (n=%d, conf_media=%.3f)",
                    len(componentes),
                    confianca ** (1.0 / len(componentes)),
                )
                return self._despachar_multi(componentes, latencia_ms, confianca)

        if servico is not None and motivo_rot in _MOTIVOS_CHECAR_CATALOGO:
            av = servico.avaliar_consulta(pergunta, [])
            if (
                motivo_rot == "baixa_confianca"
                and esclarecimento is None
                and len(componentes) == 1
                and confianca >= 0.70
                and str(componentes[0].decisao) in ("executar", "clarificar")
                and av.acao == "consultar"
                and av.pronta
                and av.resposta is not None
            ):
                _LOGGER.info(
                    "Pedido único de baixa confiança promovido via validação de catálogo (conf=%.3f)",
                    confianca,
                )
                return DecisaoRoteamento(
                    modo="consulta",
                    resposta_consulta=av.resposta,
                    telemetria_nlu=_telemetria(
                        latencia_ms=latencia_ms,
                        confianca=confianca,
                        aceito=False,
                        n_componentes=1,
                        decisao_nlu="abstencao",
                        rota_final="CONFIRMAR",
                        divergencia_nlu_planejador=True,
                    ),
                )
            if av.acao == "nao_suportado" and av.resposta is not None:
                return self._decidir_direto(
                    modo="resposta_direta",
                    rota_final="NAO_RESPONDIVEL",
                    decisao_nlu="abstencao",
                    latencia_ms=latencia_ms,
                    confianca=confianca,
                    aceito=False,
                    n_componentes=len(componentes),
                    resposta_direta=av.resposta,
                )

        motivo = _MOTIVOS_ABSTENCAO.get(str(motivo_rot), "nlu_abstention")
        msg = esclarecimento or _MSG_CLARIFICAR
        return self._decidir_direto(
            modo="resposta_direta",
            rota_final="CLARIFICAR",
            decisao_nlu="abstencao",
            latencia_ms=latencia_ms,
            confianca=confianca,
            aceito=False,
            n_componentes=len(componentes),
            resposta_direta=_envelope_direto(msg, "CLARIFICAR", motivo),
        )

    def decidir(self, pergunta: str, historico: list[dict[str, Any]]) -> DecisaoRoteamento:
        """Executa NLU em passagem única e retorna a decisão de roteamento tipada."""
        t0 = time.perf_counter()
        resultado = self._obter_nlu().predizer(pergunta, _historico_texto(historico))
        latencia_ms = (time.perf_counter() - t0) * 1000.0
        seletiva = resultado.seletiva if isinstance(resultado.seletiva, dict) else {}
        anotacao = resultado.anotacao
        aceito = bool(seletiva.get("aceito_seletivo", True))
        confianca = float(resultado.confianca)
        componentes = list(anotacao.componentes)
        if not aceito or anotacao.esclarecimento is not None or not componentes:
            return self._tratar_abstencao(
                pergunta,
                componentes,
                anotacao.esclarecimento,
                seletiva.get("motivo_roteamento"),
                latencia_ms,
                confianca,
            )
        if len(componentes) > 1:
            return self._despachar_multi(componentes, latencia_ms, confianca)
        return self._despachar_unico(pergunta, componentes[0].decisao, latencia_ms, confianca)
