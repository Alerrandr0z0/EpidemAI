"""
API HTTP DO EPIDEMAI
====================
Serviço HTTP do EpidemAI:

    GET  /health            liveness puro, sem índice nem modelo
    GET  /status            estado operacional do pipeline documental
    POST /perguntar         pipeline completo (resposta JSON)
    POST /perguntar-stream  pipeline completo em SSE (token a token)
    POST /buscar            recuperação documental pura, sem LLM
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import threading
import time
from typing import Any, Literal, cast

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.sse import format_sse_event
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse

from epidemai import __version__
from epidemai.aplicacao.container import ContainerApp
from epidemai.aplicacao.contratos import PreparoAtendimento
from epidemai.aplicacao.orquestrador_chat import (
    ConfiguracaoConsultasIndisponivel,
    ConsultasIndisponiveis,
    IndiceRagIndisponivel,
    ProvedorConsultasConfig,
    RoteamentoNluIndisponivel,
)
from epidemai.core import telemetria
from epidemai.core.config import settings
from epidemai.rag.deepsearch import (
    BuscaIndisponivel,
    DeepsearchOcupado,
    PrazoDeepsearchExcedido,
    deepsearch,
)
from epidemai.rag.geracao.llm_client import LlmClient, LlmIndisponivel
from epidemai.rag.pipeline import pipeline

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger(__name__)

router = APIRouter()

_provedor_consultas_padrao = ProvedorConsultasConfig(
    lambda: settings,
    lambda cfg: LlmClient(cfg),
    obter_modelo_embedding=lambda: pipeline().obter_modelo_embedding(),
)


def obter_servico_consultas():
    """Uma instância por configuração; trocar manifesto invalida confirmações."""
    return _provedor_consultas_padrao.obter()


def obter_servico_nlu():
    """Carrega o serviço NLU sob demanda para evitar import de torch no boot."""
    from epidemai.nlu.fabrica import obter_servico_nlu as _obter

    return _obter()


def _criar_container_padrao() -> ContainerApp:
    return ContainerApp.padrao(
        obter_settings=lambda: settings,
        obter_pipeline=lambda: pipeline(),
        obter_deepsearch=lambda: deepsearch(),
        obter_consultas=lambda: obter_servico_consultas(),
        obter_nlu=lambda: obter_servico_nlu(),
    )


def _obter_container(request: Request) -> ContainerApp:
    container = getattr(request.app.state, "container", None)
    return container if isinstance(container, ContainerApp) else _criar_container_padrao()


def _reg_base(rota: str, req: Requisicao) -> dict[str, Any]:
    return {
        "rota": rota,
        "msg": req.mensagem,
        "n_hist": len(req.historico),
        "hist_chars": sum(len(m.content) for m in req.historico),
        "n_imagens": len(req.imagens),
    }


def _midia(req: Requisicao) -> dict[str, Any] | None:
    return {"imagens": [m.model_dump() for m in req.imagens]} if req.imagens else None


def _sse(evento: dict[str, Any]) -> bytes:
    return cast(bytes, format_sse_event(data_str=json.dumps(evento)))


def _ignorar_cache_request(request: Request) -> bool:
    cc = request.headers.get("cache-control", "").lower()
    return "no-cache" in cc or "no-store" in cc


class Mensagem(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=8000)


class Imagem(BaseModel):
    """Imagem da pergunta atual em base64 sem prefixo data: (~6 MB decodificados)."""

    media_type: Literal["image/png", "image/jpeg", "image/webp"] = "image/jpeg"
    dados: str = Field(min_length=16, max_length=8_100_000)


class Requisicao(BaseModel):
    """Pergunta, histórico textual e no máximo uma imagem na pergunta atual."""

    model_config = ConfigDict(
        json_schema_extra={
            "not": {
                "required": ["imagens", "confirmacao_consulta"],
                "properties": {
                    "imagens": {"type": "array", "minItems": 1},
                    "confirmacao_consulta": {"type": "string"},
                },
            },
        }
    )

    mensagem: str = Field(min_length=1, max_length=2000)
    historico: list[Mensagem] = Field(default_factory=list, max_length=20)
    imagens: list[Imagem] = Field(default_factory=list, max_length=1)
    confirmacao_consulta: str | None = Field(default=None, max_length=8192, repr=False)

    @model_validator(mode="before")
    @classmethod
    def _validar_midia_e_confirmacao(cls, dados: Any) -> Any:
        if isinstance(dados, dict) and dados.get("audios"):
            raise ValueError("áudio não é suportado; anexe uma imagem")
        if (
            isinstance(dados, dict)
            and dados.get("imagens")
            and dados.get("confirmacao_consulta") is not None
        ):
            raise ValueError("imagem não pode acompanhar confirmação de consulta")
        return dados


def _preparo_requisicao(request: Request, p: Any) -> PreparoAtendimento:
    preparo = getattr(request.state, "preparo", None)
    return preparo if isinstance(preparo, PreparoAtendimento) else PreparoAtendimento(modo="rag", pipeline=p)


def _registrar_resposta_ok(
    reg: dict[str, Any], resultado: dict[str, Any], t0: float, *, n_hits: int
) -> dict[str, Any]:
    resultado["latencia_total_s"] = round(time.perf_counter() - t0, 2)
    reg.update(
        n_hits=n_hits,
        chars=len(resultado.get("resposta", "")),
        selo=resultado.get("selo"),
        guard_ok=bool((resultado.get("guard") or {}).get("aprovado")),
        total_s=resultado["latencia_total_s"],
        concluiu=True,
    )
    telemetria.registrar(**reg)
    return resultado


def exige_indice(request: Request, req: Requisicao | None = None):
    """Resolve roteamento e disponibilidade antes do stream começar (garante 503 HTTP)."""
    request.state.inicio_requisicao = time.perf_counter()
    request.state.preparo = None
    container = _obter_container(request)
    permitir_consultas = (
        req is not None and request.url.path in ("/perguntar", "/perguntar-stream")
    )
    try:
        preparo = container.orquestrador_chat.preparar(
            req.mensagem if req is not None else "",
            [m.model_dump() for m in req.historico] if req is not None else [],
            tem_imagem=bool(req.imagens) if req is not None else False,
            confirmacao_consulta=req.confirmacao_consulta if req is not None else None,
            permitir_consultas=permitir_consultas,
        )
    except ConfiguracaoConsultasIndisponivel as exc:
        raise HTTPException(503, "configuração de consultas indisponível") from exc
    except ConsultasIndisponiveis as exc:
        if req is not None:
            telemetria.registrar(
                **_reg_base(request.url.path.strip("/"), req),
                erro="consultas",
                concluiu=False,
                total_s=round(time.perf_counter() - request.state.inicio_requisicao, 2),
            )
        raise HTTPException(503, "serviço de consultas indisponível") from exc
    except IndiceRagIndisponivel as exc:
        raise HTTPException(
            status_code=503,
            detail=f"índice RAG indisponível; rode `python -m epidemai.rag.indexacao.indexar`: {exc.erro_indice}",
        ) from exc
    except RoteamentoNluIndisponivel as exc:
        if req is not None:
            telemetria.registrar(
                **_reg_base(request.url.path.strip("/"), req),
                erro="nlu",
                concluiu=False,
                total_s=round(time.perf_counter() - request.state.inicio_requisicao, 2),
            )
        raise HTTPException(503, "serviço NLU indisponível") from exc
    request.state.preparo = preparo
    return None if preparo.modo in ("consulta", "resposta_direta") else preparo.pipeline


@router.get("/health")
def health() -> dict[str, Any]:
    """Liveness puro: não instancia pipeline, não abre SQLite e não chama o LLM."""
    return {"status": "ok", "servico": "epidemai", "versao": __version__}


@router.get("/status")
def status(request: Request) -> dict[str, Any]:
    return _obter_container(request).status()


@router.post("/perguntar")
def perguntar(req: Requisicao, request: Request, p=Depends(exige_indice)) -> dict[str, Any]:
    t0 = getattr(request.state, "inicio_requisicao", None) or time.perf_counter()
    reg = _reg_base("perguntar", req)
    hist = [m.model_dump() for m in req.historico]
    preparo = _preparo_requisicao(request, p)
    if preparo.telemetria_nlu:
        reg.update(preparo.telemetria_nlu)
    orquestrador = _obter_container(request).orquestrador_chat

    if preparo.modo in ("consulta", "resposta_direta"):
        resultado = orquestrador.responder(preparo, req.mensagem, hist)
        return _registrar_resposta_ok(reg, resultado, t0, n_hits=len(resultado.get("fontes", [])))

    ok = False
    try:
        resultado = orquestrador.responder(
            preparo,
            req.mensagem,
            hist,
            midia=_midia(req),
            ignorar_cache=_ignorar_cache_request(request),
        )
        ok = True
    except TimeoutError as e:
        raise HTTPException(status_code=504, detail="timeout na recuperação RAG") from e
    except LlmIndisponivel as e:
        raise HTTPException(status_code=502, detail=f"falha no LLM: {e}") from e
    except Exception as e:
        log.exception("falha no pipeline")
        raise HTTPException(status_code=502, detail=f"falha no RAG: {e}") from e
    finally:
        if not ok:
            reg["erro"] = "pipeline"
            reg["total_s"] = round(time.perf_counter() - t0, 2)
            reg["concluiu"] = False
            telemetria.registrar(**reg)
    return _registrar_resposta_ok(
        reg, resultado, t0, n_hits=int(resultado["recuperacao"]["n_hits"])
    )


@router.post("/perguntar-stream")
async def perguntar_stream(
    req: Requisicao, request: Request, p=Depends(exige_indice)
) -> StreamingResponse:
    """Pipeline completo em SSE (`inicio`, `delta`, `fim`, `latencia_total_s`)."""
    hist = [m.model_dump() for m in req.historico]
    t0 = getattr(request.state, "inicio_requisicao", None) or time.perf_counter()
    reg = _reg_base("perguntar-stream", req)
    concluiu = False
    preparo = _preparo_requisicao(request, p)
    if preparo.telemetria_nlu:
        reg.update(preparo.telemetria_nlu)
    orquestrador = _obter_container(request).orquestrador_chat
    latencia_consulta = (
        round(time.perf_counter() - t0, 2)
        if preparo.modo in ("consulta", "resposta_direta")
        else None
    )
    iterador = orquestrador.responder_stream(
        preparo,
        req.mensagem,
        hist,
        midia=_midia(req),
        latencia_consulta_s=latencia_consulta,
        ignorar_cache=_ignorar_cache_request(request),
    )

    def proximo_evento():
        try:
            return next(iterador)
        except StopIteration:
            return None

    async def gerar():
        nonlocal concluiu
        try:
            while True:
                try:
                    evento = await run_in_threadpool(proximo_evento)
                except TimeoutError:
                    reg["erro"] = "pipeline"
                    yield _sse({
                        "tipo": "erro",
                        "codigo": "timeout_recuperacao",
                        "erro": "timeout na recuperação RAG",
                    })
                    break
                except LlmIndisponivel as e:
                    log.warning("stream: LLM indisponível: %s", e)
                    reg["erro"] = "LlmIndisponivel"
                    yield _sse({"tipo": "erro", "erro": f"falha no LLM: {e}"})
                    break
                except Exception as e:
                    log.exception("stream: falha no pipeline")
                    reg["erro"] = type(e).__name__
                    yield _sse({"tipo": "erro", "erro": f"falha no RAG: {e}"})
                    break
                if evento is None:
                    concluiu = True
                    break

                tipo = evento.get("tipo")
                if tipo == "inicio":
                    reg["recuperacao_s"] = round(time.perf_counter() - t0, 2)
                    reg["n_hits"] = evento.get("n_hits")
                    reg["ctx_chars"] = evento.get("contexto_chars")
                elif tipo == "delta":
                    reg.setdefault("primeiro_delta_s", round(time.perf_counter() - t0, 2))
                elif tipo == "fim":
                    reg["selo"] = evento.get("selo")
                    reg["chars"] = len(evento.get("resposta") or "")
                    reg["guard_ok"] = bool((evento.get("guard") or {}).get("aprovado"))
                elif tipo == "erro":
                    reg["erro"] = "pipeline"
                yield _sse(evento)
        finally:
            try:
                iterador.close()
            except Exception:
                log.exception("stream: falha ao fechar o pipeline")
            reg["total_s"] = round(time.perf_counter() - t0, 2)
            reg["concluiu"] = concluiu
            telemetria.registrar(**reg)

        yield _sse({"tipo": "latencia_total_s", "valor": round(time.perf_counter() - t0, 2)})

    return StreamingResponse(
        gerar(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/buscar")
def buscar(req: Requisicao, request: Request, p=Depends(exige_indice)) -> dict[str, Any]:
    """Recuperação documental pura sem inferência LLM."""
    hist = [m.model_dump() for m in req.historico] if req.historico else None
    preparo = _preparo_requisicao(request, p)
    orquestrador = _obter_container(request).orquestrador_chat
    try:
        return cast(dict[str, Any], orquestrador.buscar(preparo, req.mensagem, hist))
    except TimeoutError as e:
        raise HTTPException(status_code=504, detail="timeout na recuperação RAG") from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"falha na recuperação: {e}") from e


class RequisicaoDeepsearch(BaseModel):
    """Pergunta para busca na web (SearXNG), sem histórico nem imagem."""

    mensagem: str = Field(min_length=1, max_length=500)


def exige_searxng(request: Request):
    """Valida disponibilidade do SearXNG antes do stream começar."""
    container = _obter_container(request)
    d, timeout = container.preparar_deepsearch()
    deadline = time.monotonic() + timeout
    if timeout <= 0:
        raise HTTPException(status_code=504, detail="prazo do deepsearch excedido")
    ok, motivo = d.disponivel(timeout=min(2.0, timeout))
    if time.monotonic() >= deadline:
        raise HTTPException(status_code=504, detail="prazo do deepsearch excedido")
    if not ok:
        raise HTTPException(status_code=503, detail=f"deepsearch indisponível: {motivo}")
    return d, deadline


@router.post("/deepsearch")
async def deepsearch_responder(
    req: RequisicaoDeepsearch, d=Depends(exige_searxng)
) -> dict[str, Any]:
    """Busca na web + resposta com lastro e fontes (selo ``WEB``)."""
    d, deadline = d
    t0 = time.perf_counter()
    reg: dict[str, Any] = {"rota": "deepsearch", "msg": req.mensagem}
    ok = False
    try:
        restante = deadline - time.monotonic()
        if restante <= 0:
            raise PrazoDeepsearchExcedido("prazo total do deepsearch excedido")
        resultado = await asyncio.wait_for(
            run_in_threadpool(d.pesquisar, req.mensagem, deadline=deadline),
            timeout=restante,
        )
        ok = True
    except (asyncio.TimeoutError, TimeoutError, PrazoDeepsearchExcedido) as e:
        raise HTTPException(status_code=504, detail="prazo do deepsearch excedido") from e
    except DeepsearchOcupado as e:
        raise HTTPException(status_code=503, detail="deepsearch ocupado; tente novamente") from e
    except BuscaIndisponivel as e:
        raise HTTPException(status_code=503, detail=f"deepsearch indisponível: {e}") from e
    except LlmIndisponivel as e:
        raise HTTPException(status_code=502, detail=f"falha no LLM: {e}") from e
    except Exception as e:
        log.exception("falha no deepsearch")
        raise HTTPException(status_code=502, detail=f"falha no deepsearch: {e}") from e
    finally:
        reg["total_s"] = round(time.perf_counter() - t0, 2)
        reg["concluiu"] = ok
        if not ok:
            reg["erro"] = "pipeline"
        telemetria.registrar(**reg)
    resultado["latencia_total_s"] = reg["total_s"]
    return cast(dict[str, Any], resultado)


@router.post("/deepsearch-stream")
def deepsearch_stream(
    req: RequisicaoDeepsearch, d=Depends(exige_searxng)
) -> StreamingResponse:
    """Protocolo SSE do deepsearch com eventos ``passo``."""
    d, deadline = d
    t0 = time.perf_counter()
    reg: dict[str, Any] = {"rota": "deepsearch-stream", "msg": req.mensagem}
    concluiu = False
    iterador = d.pesquisar_stream(req.mensagem, deadline=deadline)
    trava = threading.Lock()
    abandonado = False

    def proximo_evento():
        with trava:
            try:
                return next(iterador)
            except StopIteration:
                return None

    def fechar_quando_livre():
        with trava:
            try:
                iterador.close()
            except Exception:
                log.exception("deepsearch-stream: falha ao fechar após prazo")

    async def gerar():
        nonlocal concluiu, abandonado
        try:
            while True:
                try:
                    restante = deadline - time.monotonic()
                    if restante <= 0:
                        raise asyncio.TimeoutError
                    evento = await asyncio.wait_for(
                        run_in_threadpool(proximo_evento), timeout=restante
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    abandonado = True
                    reg["erro"] = "prazo_excedido"
                    yield _sse({
                        "tipo": "erro",
                        "codigo": "prazo_excedido",
                        "erro": "prazo do deepsearch excedido",
                    })
                    threading.Thread(target=fechar_quando_livre, daemon=True).start()
                    break
                except DeepsearchOcupado:
                    reg["erro"] = "ocupado"
                    yield _sse({
                        "tipo": "erro",
                        "codigo": "ocupado",
                        "erro": "deepsearch ocupado; tente novamente",
                    })
                    break
                except PrazoDeepsearchExcedido:
                    reg["erro"] = "prazo_excedido"
                    yield _sse({
                        "tipo": "erro",
                        "codigo": "prazo_excedido",
                        "erro": "prazo do deepsearch excedido",
                    })
                    break
                except BuscaIndisponivel as e:
                    log.warning("deepsearch-stream: SearXNG caiu: %s", e)
                    reg["erro"] = "BuscaIndisponivel"
                    yield _sse({"tipo": "erro", "erro": f"deepsearch indisponível: {e}"})
                    break
                except LlmIndisponivel as e:
                    log.warning("deepsearch-stream: LLM indisponível: %s", e)
                    reg["erro"] = "LlmIndisponivel"
                    yield _sse({"tipo": "erro", "erro": f"falha no LLM: {e}"})
                    break
                except Exception as e:
                    log.exception("deepsearch-stream: falha no pipeline")
                    reg["erro"] = type(e).__name__
                    yield _sse({"tipo": "erro", "erro": f"falha no deepsearch: {e}"})
                    break
                if evento is None:
                    concluiu = True
                    break
                tipo = evento.get("tipo")
                if tipo == "passo":
                    reg["passos"] = evento
                elif tipo == "inicio":
                    reg["passos_s"] = round(time.perf_counter() - t0, 2)
                elif tipo == "delta":
                    reg.setdefault("primeiro_delta_s", round(time.perf_counter() - t0, 2))
                elif tipo == "fim":
                    reg["selo"] = evento.get("selo")
                    reg["chars"] = len(evento.get("resposta") or "")
                    reg["guard_ok"] = bool((evento.get("guard") or {}).get("aprovado"))
                elif tipo == "erro":
                    reg["erro"] = "pipeline"
                yield _sse(evento)
        finally:
            if not abandonado:
                try:
                    iterador.close()
                except Exception:
                    log.exception("deepsearch-stream: falha ao fechar")
            reg["total_s"] = round(time.perf_counter() - t0, 2)
            reg["concluiu"] = concluiu
            telemetria.registrar(**reg)
        yield _sse({"tipo": "latencia_total_s", "valor": round(time.perf_counter() - t0, 2)})

    return StreamingResponse(
        gerar(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@asynccontextmanager
async def _ciclo(app: FastAPI):
    """Lifespan que apenas registra o estado no boot; ausência de índice retorna 503 nas rotas."""
    container = getattr(app.state, "container", None) or _criar_container_padrao()
    container.iniciar_ciclo(log)
    yield
    log.info("encerrando EpidemAI")


def criar_app(container: ContainerApp | None = None) -> FastAPI:
    app = FastAPI(
        title="EpidemAI",
        version=__version__,
        lifespan=_ciclo,
        description=(
            "Recuperação e composição de contexto sobre os Guias de Vigilância "
            "em Saúde do Ministério da Saúde. O selo epistêmico é atribuído aqui, "
            "nunca pelo modelo."
        ),
    )
    app.state.container = container if container is not None else _criar_container_padrao()
    app.include_router(router)
    return app


app = criar_app()


def servir() -> None:
    """Ponto de entrada do console script ``epidemai-serve`` (bind em loopback)."""
    import uvicorn

    uvicorn.run(
        app,
        host=settings.serve_host,
        port=settings.serve_port,
        log_level="info",
    )
