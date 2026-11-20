"""
API HTTP DO EPIDEMAI
====================
O serviço. Antes o RAG só existia como lib importada pelo SRAGBack; agora é
um processo próprio que qualquer cliente pode chamar — inclusive sem Python.

    GET  /health          liveness, não toca índice nem modelo
    GET  /status          forma consumida pelo SRAGFront
    POST /perguntar       o pipeline completo (resposta inteira)
    POST /perguntar-stream  o mesmo pipeline em SSE, token a token (§54)
    POST /buscar          recuperação pura, sem LLM (depuração de ranking)

/health responde mesmo com o índice ausente ou o LLM fora do ar: é para o
supervisor distinguir "processo morreu" de "dependência caiu".
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.sse import format_sse_event
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse

from . import __version__, telemetria
from .deepsearch import BuscaIndisponivel, DeepsearchOcupado, PrazoDeepsearchExcedido, deepsearch
from .config import settings
from .llm_client import LlmClient, LlmIndisponivel
from .pipeline import pipeline

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger(__name__)

router = APIRouter()

_consultas_lock = threading.Lock()
_consultas_chave = None
_consultas_servico = None


def obter_servico_consultas():
    """Uma instância por configuração; trocar manifesto invalida confirmações."""
    global _consultas_chave, _consultas_servico
    from .consultas_externas import Catalogo
    from .orquestracao_externa import ServicoConsultas

    with _consultas_lock:
        try:
            path = settings.capacidades_path
            conteudo = b""
            if path is not None:
                with path.open("rb") as arquivo:
                    conteudo = arquivo.read(256 * 1024 + 1)
                if len(conteudo) > 256 * 1024:
                    raise ValueError("catálogo excede limite")
            chave = (str(path), hashlib.sha256(conteudo).digest(),
                     tuple((k, repr(v)) for k, v in vars(settings).items()
                           if k.startswith("llm_")))
            if chave != _consultas_chave:
                # Não reutilizar um segredo de uma configuração anterior.
                _consultas_servico = None
                _consultas_chave = None
                catalogo = Catalogo.model_validate_json(conteudo) if path is not None else Catalogo(operacoes=[])
                _consultas_servico = ServicoConsultas(catalogo, LlmClient(settings))
                _consultas_chave = chave
            return _consultas_servico
        except Exception as e:
            _consultas_servico = None
            _consultas_chave = None
            raise HTTPException(503, "configuração de consultas indisponível") from e


def _reg_base(rota: str, req: Requisicao) -> dict:
    """Campos de forma comuns aos dois endpoints de resposta (§62.25)."""
    return {"rota": rota, "msg": req.mensagem,
            "n_hist": len(req.historico),
            "hist_chars": sum(len(m.content) for m in req.historico),
            "n_imagens": len(req.imagens)}


def _midia(req: Requisicao) -> dict | None:
    """Payload de imagem para o pipeline, ou None no caminho textual."""
    if not req.imagens:
        return None
    return {"imagens": [m.model_dump() for m in req.imagens]}


def _sse(evento: dict) -> bytes:
    """Um evento SSE no mesmo formato que o `EventSourceResponse` produzia."""
    return format_sse_event(data_str=json.dumps(evento))


class Mensagem(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    # 8000 e não 4000. Derivação: o serviço monta a mensagem do usuário como
    # `Contexto:\n<orçamento de 4800 chars>\n\nPergunta: <até 2000 chars>`, mais
    # ~30 chars de moldura. Com o teto em 4000, o cliente que devolve o que
    # RECEBEU era recusado com HTTP 422 (`string_too_long`) — medido, com o
    # contexto do turno 1 (3979 chars): a mensagem fica com 4002 chars e o
    # serviço rejeitava a própria saída.
    #
    # Por que elevar é seguro: o `montar_mensagens` descarta o bloco de
    # contexto das mensagens de usuário do histórico (§61.8), então o texto
    # grande é aceito e **não entra no prompt**. O teto aqui limita o que se
    # aceita, não o que se processa; o prompt continua com um único bloco de
    # contexto. Sem essa normalização, subir o teto seria multiplicar o prefill.
    content: str = Field(min_length=1, max_length=8000)


class Imagem(BaseModel):
    """Imagem da pergunta atual; o front manda base64 sem o prefixo data:.

    O limite de tamanho é a primeira barreira; o wrapper valida a magic bytes
    e o teto real (6 MB) antes de enfileirar. O `media_type` declarado precisa
    bater com o conteúdo — o wrapper confere.
    """

    media_type: Literal["image/png", "image/jpeg", "image/webp"] = "image/jpeg"
    dados: str = Field(min_length=16, max_length=8_100_000)


class Requisicao(BaseModel):
    """Pergunta, histórico textual e no máximo uma imagem na pergunta atual.

    Imagem só acompanha a última pergunta: o histórico é a linha da conversa
    (texto), não uma pilha de imagens antigas. Áudio saiu do escopo (exigia
    microfone/HTTPS e não era requisito de produto); request antigo com
    `audios` é recusado explicitamente, em vez de virar texto em silêncio.
    """

    model_config = ConfigDict(json_schema_extra={
        # Publica a mesma exclusão do validador, inclusive token vazio.
        "not": {
            "required": ["imagens", "confirmacao_consulta"],
            "properties": {
                "imagens": {"type": "array", "minItems": 1},
                "confirmacao_consulta": {"type": "string"},
            },
        },
    })

    mensagem: str = Field(min_length=1, max_length=2000)
    historico: list[Mensagem] = Field(default_factory=list, max_length=20)
    imagens: list[Imagem] = Field(default_factory=list, max_length=1)
    confirmacao_consulta: str | None = Field(default=None, max_length=8192, repr=False)

    @model_validator(mode="before")
    @classmethod
    def _sem_audio(cls, dados):
        if isinstance(dados, dict) and dados.get("audios"):
            raise ValueError("áudio não é suportado; anexe uma imagem")
        if isinstance(dados, dict) and dados.get("imagens") and dados.get("confirmacao_consulta") is not None:
            raise ValueError("imagem não pode acompanhar confirmação de consulta")
        return dados


def exige_indice(request: Request, req: Requisicao | None = None):
    """Pipeline pronto, ou 503 — como dependência, não como guarda no corpo.

    Correção 2026-10-17: o mesmo bloco `if not p.indice_ok: raise HTTPException`
    estava copiado em `/perguntar`, `/perguntar-stream` e `/buscar` (com duas
    mensagens diferentes, o que é a forma de uma delas ficar desatualizada).
    E ao migrar `/perguntar-stream` para a SSE nativa (§60.1) a cópia deixou de
    poder ficar no corpo da função: num endpoint que faz `yield`, o corpo só
    roda na **primeira** iteração, ou seja depois que os headers já foram
    enviados — o `HTTPException(503)` chegaria ao cliente como stream quebrado,
    que é a falha que o docstring do endpoint diz explicitamente querer evitar.

    Dependência resolve os dois: o FastAPI resolve `Depends` antes de chamar a
    função, então o 503 sai como status HTTP de verdade, e há uma única
    mensagem. `/buscar` ganhou a dica de reindexar, que antes não tinha.
    """
    request.state.inicio_requisicao = time.perf_counter()
    request.state.resposta_consulta = None
    if req is not None and not req.imagens and request.url.path in ("/perguntar", "/perguntar-stream"):
        try:
            resultado = obter_servico_consultas().responder(
                req.mensagem, [m.model_dump() for m in req.historico],
                confirmacao=req.confirmacao_consulta,
            )
        except HTTPException:
            raise
        except Exception as e:
            telemetria.registrar(**_reg_base(request.url.path.strip("/"), req),
                                erro="consultas", concluiu=False,
                                total_s=round(time.perf_counter() - request.state.inicio_requisicao, 2))
            raise HTTPException(503, "serviço de consultas indisponível") from e
        if resultado is not None:
            request.state.resposta_consulta = dict(resultado)
            return None
    p = pipeline()
    if not p.indice_ok:
        raise HTTPException(
            status_code=503,
            detail=f"índice RAG indisponível; rode `python -m epidemai.indexar`: {p.erro_indice}",
        )
    return p


@router.get("/health")
def health() -> dict:
    """Liveness puro: não instancia o pipeline, não abre sqlite, não fala com o LLM."""
    return {"status": "ok", "servico": "epidemai", "versao": __version__}


@router.get("/status")
def status() -> dict:
    p = pipeline()
    return p.status()


@router.post("/perguntar")
def perguntar(req: Requisicao, request: Request, p=Depends(exige_indice)) -> dict:
    t0 = request.state.inicio_requisicao
    reg = _reg_base("perguntar", req)
    hist = [m.model_dump() for m in req.historico]

    resultado = request.state.resposta_consulta
    if resultado is not None:
        resultado["latencia_total_s"] = round(time.perf_counter() - t0, 2)
        reg.update(n_hits=len(resultado.get("fontes", [])),
                   chars=len(resultado.get("resposta", "")), selo=resultado.get("selo"),
                   guard_ok=bool((resultado.get("guard") or {}).get("aprovado")),
                   total_s=resultado["latencia_total_s"], concluiu=True)
        telemetria.registrar(**reg)
        return resultado

    ok = False
    try:
        # historico vai como dict: o LLM só precisa de role/content, e assim o
        # pipeline não depende de pydantic nem de nada do SRAGBack.
        resultado = p.responder(req.mensagem, hist, midia=_midia(req))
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
            # nunca a mensagem da exceção: ela pode ecoar o payload
            reg["erro"] = "pipeline"
            reg["total_s"] = round(time.perf_counter() - t0, 2)
            reg["concluiu"] = False
            telemetria.registrar(**reg)
    reg.update(n_hits=resultado["recuperacao"]["n_hits"],
               chars=len(resultado["resposta"]),
               selo=resultado["selo"],
               guard_ok=bool(resultado["guard"].get("aprovado")))
    resultado["latencia_total_s"] = round(time.perf_counter() - t0, 2)
    reg["total_s"] = resultado["latencia_total_s"]
    reg["concluiu"] = True
    telemetria.registrar(**reg)
    return resultado


@router.post("/perguntar-stream")
async def perguntar_stream(req: Requisicao, request: Request, p=Depends(exige_indice)) -> StreamingResponse:
    """Pipeline completo em SSE — a resposta chega token a token.

    Ganho de **latência percebida** (§54.1). Remedido no caminho real em
    2026-10-17, 3 perguntas, stream e não-stream na mesma pergunta:

        recuperação        1,2 s
        1º token (do POST)  5,1-7,0 s
        total do stream     8,5-12,1 s   |  do não-stream 8,6-12,2 s
        ganho percebido     3,4-5,2 s     (mediana 4,2 s)

    O stream não custa throughput (os dois totais batem dentro de 0,4 s) e o
    texto é idêntico ao de `/perguntar` (620/620, 618/618, 809/809 chars).

    O número de "~1,0 s até o primeiro token" que este docstring carregava
    antes vinha do §54.1, medido com um prompt **sem contexto** — ver a nota
    longa em `pipeline.responder_stream`. Para o caminho real ele é ~4 s de
    ganho, não ~9 s.

    `text/event-stream`, um JSON por `data:`. Eventos, na ordem:

        inicio  -- fontes + nº de hits; chega antes do 1º token, então o
                  frontend pode mostrar a auditoria enquanto escreve
        delta   -- fragmento de texto (repetido)
        fim     -- texto completo, selo e veredito do guard

    O `guard` vai no `fim` porque verifica a resposta inteira e **não reescreve**
    (§49): o frontend pode estar mostrando texto reprovado por alguns
    milissegundos, e é isso que o selo resolve. Se preferir bloquear até o
    veredito, use `/perguntar`.

    **O índice é verificado antes do stream começar** — depois que o corpo
    começou, um erro tem que virar um evento, não um status HTTP, senão o
    cliente recebe 200 e um corpo truncado sem explicação. Isso é o que a
    dependência `exige_indice` garante: ela resolve antes de a resposta
    começar, então o 503 acontece antes do primeiro byte.

    ### Por que `StreamingResponse` manual e não o gerador nativo (§60.1)

    A versão nativa (`response_class=EventSourceResponse` + endpoint com
    `yield`) dá framing e keep-alive, mas **não propaga o disconnect**: o
    `_sse_producer_cm` do FastAPI roda o gerador numa task desacoplada da
    resposta e só a encerra quando o corpo termina. Medido em 2026-10-21 com
    o wrapper: o cliente fechou no 3º delta e a geração ainda produziu 1000
    chars, sem `abandonado` — igual com gerador síncrono e async, e
    `is_disconnected` não via o evento porque o listener da resposta o
    consome.

    Aqui o `StreamingResponse` itera um gerador **async** direto. No
    disconnect o Starlette cancela a task e o `finally` fecha o pipeline
    (GeneratorExit até o `httpx.stream` do LlmClient) — o wrapper abandona.
    O framing continua por `format_sse_event`, com o mesmo JSON e `data:`.
    O que se perde é o ping de 15 s: o maior silêncio real é o prefill
    (~2,7 s) e o nginx tem `proxy_read_timeout 600s`; se algum cliente for
    para uma rede com idle timeout curto, o ping volta como task de
    keep-alive.

    O `json.dumps` não usa `ensure_ascii=False`: acentos vão escapados no
    fio. É o mesmo JSON — `json.loads`/`JSON.parse` devolvem a mesma string.

    O `latencia_total_s` é emitido em **todos** os caminhos terminais. Antes
    ele estava dentro do `try` e sumia justamente quando algo falhava, que é
    quando a latência é a informação que interessa.
    """
    hist = [m.model_dump() for m in req.historico]
    t0 = request.state.inicio_requisicao
    reg = _reg_base("perguntar-stream", req)
    concluiu = False

    resultado = request.state.resposta_consulta
    if resultado is not None:
        # A dependência já planejou/executou antes dos headers (pode aguardar
        # o timeout HTTP do serviço). Aqui não há inferência nem I/O externo.
        resultado["latencia_total_s"] = round(time.perf_counter() - t0, 2)

        def eventos_consulta():
            yield {"tipo": "inicio", "fontes": resultado.get("fontes", []),
                   "n_hits": len(resultado.get("fontes", []))}
            if resultado.get("resposta"):
                yield {"tipo": "delta", "texto": resultado["resposta"]}
            yield {**resultado, "tipo": "fim"}

        iterador = eventos_consulta()
    else:
        iterador = p.responder_stream(req.mensagem, hist, midia=_midia(req))

    def proximo_evento():
        """Puxa um evento do pipeline síncrono; None = fim."""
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
                    yield _sse({"tipo": "erro", "codigo": "timeout_recuperacao",
                                "erro": "timeout na recuperação RAG"})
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
                    # até o evento `inicio` rodou a recuperação + empacotamento
                    reg["recuperacao_s"] = round(time.perf_counter() - t0, 2)
                    reg["n_hits"] = evento.get("n_hits")
                    reg["ctx_chars"] = evento.get("contexto_chars")
                elif tipo == "delta":
                    reg.setdefault("primeiro_delta_s",
                                   round(time.perf_counter() - t0, 2))
                elif tipo == "fim":
                    reg["selo"] = evento.get("selo")
                    reg["chars"] = len(evento.get("resposta") or "")
                    reg["guard_ok"] = bool((evento.get("guard") or {}).get("aprovado"))
                elif tipo == "erro":
                    reg["erro"] = "pipeline"
                yield _sse(evento)
        finally:
            # No disconnect o Starlette cancela este gerador async; o
            # `finally` fecha o pipeline, que leva GeneratorExit até o
            # `httpx.stream` do LlmClient e faz o wrapper abandonar o motor.
            try:
                iterador.close()
            except Exception:
                log.exception("stream: falha ao fechar o pipeline")
            reg["total_s"] = round(time.perf_counter() - t0, 2)
            reg["concluiu"] = concluiu
            telemetria.registrar(**reg)

        yield _sse({"tipo": "latencia_total_s",
                    "valor": round(time.perf_counter() - t0, 2)})

    return StreamingResponse(
        gerar(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            # nginx buffera resposta por default; sem isto o SSE chega de
            # uma vez só no fim e o streaming vira enfeite.
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/buscar")
def buscar(req: Requisicao, p=Depends(exige_indice)) -> dict:
    """Recuperação sem LLM. Útil para ver o ranking antes de gastar uma inferência."""
    hist = [m.model_dump() for m in req.historico] if req.historico else None
    try:
        return p.buscar(req.mensagem, hist)
    except TimeoutError as e:
        raise HTTPException(status_code=504, detail="timeout na recuperação RAG") from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"falha na recuperação: {e}") from e


# ------------------------------------------------------- deepsearch §78 ----

class RequisicaoDeepsearch(BaseModel):
    """Pergunta para a busca na web. Sem histórico e sem imagem de propósito:
    o contexto é o que a BUSCA achar nesta rodada — histórico de turno
    anterior reenviaria contexto de outra rodada `[Fonte N]` com duelo de
    numeração (mesma exigência de auditabilidade de /perguntar)."""
    mensagem: str = Field(min_length=1, max_length=500)


def exige_searxng():
    """SearXNG é dependência de serviço do deepsearch.

    Mesmo padrão de `exige_indice`: resolve ANTES da resposta, para o 503
    sair como status de verdade (e não como stream quebrado)."""
    d = deepsearch()
    timeout = getattr(getattr(d, "cfg", None), "deepsearch_timeout", settings.deepsearch_timeout)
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
async def deepsearch_responder(req: RequisicaoDeepsearch,
                               d=Depends(exige_searxng)) -> dict:
    """Busca na web + resposta com lastro e fontes (selo `WEB`).

    O selo marca que a fonte não é o corpus do MS: cada `fontes[]` carrega
    `url`, `dominio` e `autoridade` (whitelist §77); `pagina` é sempre
    `null` — o front que já oculta "p. N" quando null não precisa mudar."""
    d, deadline = d
    t0 = time.perf_counter()
    reg = {"rota": "deepsearch", "msg": req.mensagem}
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
    except (asyncio.TimeoutError, TimeoutError) as e:
        raise HTTPException(status_code=504,
                            detail="prazo do deepsearch excedido") from e
    except DeepsearchOcupado as e:
        raise HTTPException(status_code=503, detail="deepsearch ocupado; tente novamente") from e
    except PrazoDeepsearchExcedido as e:
        raise HTTPException(status_code=504, detail="prazo do deepsearch excedido") from e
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
    return resultado


@router.post("/deepsearch-stream")
def deepsearch_stream(req: RequisicaoDeepsearch,
                      d=Depends(exige_searxng)) -> StreamingResponse:
    """Mesmo protocolo de `/perguntar-stream` mais os eventos `passo`.

    Ordem: `passo` (busca/fetch/pool, com latências) → `inicio` (fontes já
    com url e autoridade) → `delta`... → `aviso_guard` (provisório) → `fim`
    (resposta completa, selo WEB/SEM_RESPOSTA, guard e passos)."""
    d, deadline = d
    t0 = time.perf_counter()
    reg: dict = {"rota": "deepsearch-stream", "msg": req.mensagem}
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
        # O thread que já está dentro de `next()` não pode ser interrompido;
        # fecha o gerador apenas depois que ele devolver o controle.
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
                        run_in_threadpool(proximo_evento), timeout=restante)
                except (asyncio.TimeoutError, TimeoutError):
                    abandonado = True
                    reg["erro"] = "prazo_excedido"
                    yield _sse({"tipo": "erro", "codigo": "prazo_excedido",
                                "erro": "prazo do deepsearch excedido"})
                    threading.Thread(target=fechar_quando_livre,
                                     daemon=True).start()
                    break
                except DeepsearchOcupado:
                    reg["erro"] = "ocupado"
                    yield _sse({"tipo": "erro", "codigo": "ocupado",
                                "erro": "deepsearch ocupado; tente novamente"})
                    break
                except PrazoDeepsearchExcedido:
                    reg["erro"] = "prazo_excedido"
                    yield _sse({"tipo": "erro", "codigo": "prazo_excedido",
                                "erro": "prazo do deepsearch excedido"})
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
                    reg.setdefault("primeiro_delta_s",
                                   round(time.perf_counter() - t0, 2))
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
        yield _sse({"tipo": "latencia_total_s",
                    "valor": round(time.perf_counter() - t0, 2)})

    return StreamingResponse(
        gerar(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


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
    # §62.28: o primeiro POST pagava 23,2 s de carga + ~4 s de kernel frio.
    # O boot paga isso uma vez; um warmup que falha só registra — derrubar o
    # boot por causa dele seria pior que o frio que ele evita.
    if p.cfg.warmup_boot and p.indice_ok:
        try:
            log.info("warmup: %s", p.warmup())
        except Exception as e:  # noqa: BLE001
            log.warning("warmup falhou (o 1º request paga o custo): %s", e)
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
