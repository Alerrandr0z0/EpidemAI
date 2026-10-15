"""
API HTTP DO EPIDEMAI
====================
O serviço. Antes o RAG só existia como lib importada pelo SRAGBack; agora é
um processo próprio que qualquer cliente pode chamar — inclusive sem Python.

    GET  /health     liveness, não toca índice nem modelo
    GET  /status     forma consumida pelo SRAGFront
    POST /perguntar  o pipeline completo
    POST /buscar     recuperação pura, sem LLM (depuração de ranking)

/health responde mesmo com o índice ausente ou o LLM fora do ar: é para o
supervisor distinguir "processo morreu" de "dependência caiu".
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .llm_client import LlmIndisponivel
from .pipeline import pipeline

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger(__name__)

router = APIRouter()


class Mensagem(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=4000)


class Requisicao(BaseModel):
    mensagem: str = Field(min_length=1, max_length=2000)
    historico: list[Mensagem] = Field(default_factory=list, max_length=20)


@router.get("/health")
def health() -> dict:
    """Liveness puro: não instancia o pipeline, não abre sqlite, não fala com o LLM."""
    return {"status": "ok", "servico": "epidemai", "versao": __version__}


@router.get("/status")
def status() -> dict:
    p = pipeline()
    return p.status()


@router.post("/perguntar")
def perguntar(req: Requisicao) -> dict:
    p = pipeline()
    if not p.indice_ok:
        raise HTTPException(
            status_code=503,
            detail=f"índice RAG indisponível; rode `python -m epidemai.indexar`: {p.erro_indice}",
        )
    t0 = time.perf_counter()
    try:
        # historico vai como dict: o LLM só precisa de role/content, e assim o
        # pipeline não depende de pydantic nem de nada do SRAGBack.
        hist = [m.model_dump() for m in req.historico]
        resultado = p.responder(req.mensagem, hist)
    except LlmIndisponivel as e:
        raise HTTPException(status_code=502, detail=f"falha no LLM: {e}") from e
    except Exception as e:
        log.exception("falha no pipeline")
        raise HTTPException(status_code=502, detail=f"falha no RAG: {e}") from e
    resultado["latencia_total_s"] = round(time.perf_counter() - t0, 2)
    return resultado


@router.post("/buscar")
def buscar(req: Requisicao) -> dict:
    """Recuperação sem LLM. Útil para ver o ranking antes de gastar uma inferência."""
    p = pipeline()
    if not p.indice_ok:
        raise HTTPException(status_code=503, detail=f"índice RAG indisponível: {p.erro_indice}")
    try:
        return p.buscar(req.mensagem)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"falha na recuperação: {e}") from e


@asynccontextmanager
async def _ciclo(app: FastAPI):
    """lifespan no lugar de @app.on_event, que está deprecado no FastAPI >=0.109.

    O startup só loga: se o índice faltar, o serviço ainda sobe e o /perguntar
    responde 503 com a instrução de reindexar. Morrer no boot esconderia a
    causa de quem só olha o `docker compose ps`.
    """
    p = pipeline()
    log.info("índice carregado=%s erro=%s", p.indice_ok, p.erro_indice)
    log.info("LLM %s | embedding %s | rerank %s",
             p.cfg.llm_url, p.cfg.embedding_model, p.cfg.rerank_enabled)
    yield
    log.info("encerrando EpidemAI")


def criar_app() -> FastAPI:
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
    app.include_router(router)
    return app


app = criar_app()


def servir() -> None:
    """Ponto de entrada do console script `epidemai-serve`.

    Escuta em 127.0.0.1 por padrão: o serviço é interno ao SRAGBack e não
    tem autenticação. Para expor numa rede, coloque um proxy na frente —
    não troque o default achando que o bind é o controle de acesso.
    """
    import os

    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("EPIDEMAI_SERVE_HOST", "127.0.0.1"),
        port=int(os.environ.get("EPIDEMAI_SERVE_PORT", "8002")),
        log_level="info",
    )