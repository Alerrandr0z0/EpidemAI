"""
Pipeline documental de RAG: recupera, empacota contexto, chama o LLM e roda o guard.
"""
from __future__ import annotations

import logging
import re
import threading
import time

from epidemai.core import telemetria
from epidemai.core.config import Settings, settings
from .contratos import ClienteLLMProtocol, RecuperadorDocumental
from .geracao.cache_resposta import (
    CacheRespostaExacta,
    chave_cache_resposta,
    criar_cache_resposta_de_cfg,
    requisicao_elegivel_cache,
)
from .geracao.contexto import (
    INSTRUCOES,
    INSTRUCOES_ANCORA,
    ORCAMENTO_CARACTERES,
    SEM_RESPOSTA,
    build_context,
    sanitizar_saida_latex,
)
from .geracao.guard import CitationGuard
from .geracao.llm_client import LlmClient, LlmIndisponivel, montar_mensagens
from .geracao.recusa import eh_recusa
from .geracao.sintetizador_qfmds import ClienteGeracaoAuto, SintetizadorQFMDS
from .recuperacao.retriever import RetrievalTrace, Retriever, consulta_ancora

log = logging.getLogger(__name__)


def _ancorar_pergunta(pergunta: str, historico: list[dict] | None) -> str:
    """Anexa literalmente o último turno de usuário apenas em follow-ups curtos explícitos."""
    if not historico or len(pergunta.split()) > 12:
        return pergunta
    texto = pergunta.strip().casefold()
    if not (
        texto.startswith("e ")
        or re.search(
            r"\b(isso|disso|nisso|isto|disto|nisto|esse|essa|esses|essas|"
            r"desse|dessa|desses|dessas|este|esta|estes|estas|"
            r"deste|desta|destes|destas)\b",
            texto,
        )
    ):
        return pergunta
    for turno in reversed(historico):
        if turno.get("role") == "user":
            anterior = turno.get("content")
            if isinstance(anterior, str) and anterior.strip() and len(anterior) <= 1000:
                return f"{pergunta} {anterior}"
            break
    return pergunta


def _fontes(blocos) -> list[dict]:
    """Formata fontes pela posição contígua no contexto (1-based)."""
    return [
        {"n": i + 1, "citacao": b.citacao, "pagina": b.pagina, "trecho": b.trecho}
        for i, b in enumerate(blocos)
    ]


def _payload_sem_resposta(hits) -> dict:
    return {
        "resposta": SEM_RESPOSTA,
        "selo": "SEM_RESPOSTA",
        "fontes": [],
        "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
        "recuperacao": {"n_hits": len(hits), "chunks": [h.como_dict() for h in hits]},
    }


def _payload_documental(resposta: str, blocos, guard, hits) -> dict:
    return {
        "resposta": resposta,
        "selo": "DOCUMENTAL",
        "fontes": _fontes(blocos),
        "guard": guard.como_dict(),
        "recuperacao": {"n_hits": len(hits), "chunks": [h.como_dict() for h in hits]},
    }


class RagPipeline:
    """Orquestra recuperação serializada, montagem de contexto, LLM e guard."""

    def __init__(
        self,
        cfg: Settings | None = None,
        carregar_modelo: bool = False,
        *,
        llm: ClienteLLMProtocol | None = None,
        retriever: RecuperadorDocumental | None = None,
    ):
        self.cfg = cfg or settings
        self.indice_ok = False
        self.erro_indice: str | None = None
        self._lock = threading.Lock()
        self._cache_respostas: CacheRespostaExacta | None = None
        self._retriever: RecuperadorDocumental | None = retriever
        if retriever is not None:
            self.indice_ok = True
        else:
            try:
                self._retriever = Retriever(self.cfg, carregar_modelo=carregar_modelo)
                self.indice_ok = True
            except Exception as e:  # noqa: BLE001 - índice ausente não derruba o serviço
                self.erro_indice = str(e)
                log.warning("índice RAG indisponível: %s", e)
        if llm is not None:
            self.llm: ClienteLLMProtocol = llm
        else:
            modo_ger = getattr(self.cfg, "geracao_modo", "llm")
            obter_emb = self.obter_modelo_embedding if self._retriever is not None else None
            if modo_ger == "qfmds":
                self.llm = SintetizadorQFMDS(self.cfg, obter_modelo_embedding=obter_emb)
            elif modo_ger == "auto":
                self.llm = ClienteGeracaoAuto(
                    LlmClient(self.cfg),
                    SintetizadorQFMDS(self.cfg, obter_modelo_embedding=obter_emb),
                )
            else:
                self.llm = LlmClient(self.cfg)

    def llm_disponivel(self) -> bool:
        return self.llm.disponivel()

    def obter_modelo_embedding(self):
        """Expõe o modelo de embeddings do retriever para reuso sem duplicar RAM."""
        if self._retriever is None:
            raise RuntimeError(self.erro_indice or "índice RAG indisponível")
        return self._retriever.obter_modelo_embedding()

    def status(self) -> dict:
        """Forma pública de /status."""
        status = {
            "llm_disponivel": self.llm_disponivel(),
            "geracao_modo": getattr(self.cfg, "geracao_modo", "llm"),
            "indice_carregado": self.indice_ok,
            "embedding_model": self.cfg.embedding_model,
            "rerank": False,
            "fusao": "convexo",
        }
        if self._retriever is not None:
            status["embeddings_carregados"] = self._retriever.embeddings_carregados
            identidade = getattr(self._retriever, "index_identity", None)
            if identidade is not None:
                from dataclasses import asdict

                status["index_identity"] = asdict(identidade)
        return status

    def recuperar(
        self,
        pergunta: str,
        historico: list[dict] | None = None,
        trace: RetrievalTrace | None = None,
        timeout: float | None = None,
    ):
        with telemetria.span_otel("rag.recuperar", {}):
            if self._retriever is None:
                raise RuntimeError(self.erro_indice or "índice RAG indisponível")
            adquirido = self._lock.acquire(timeout=timeout if timeout is not None else -1)
            if not adquirido:
                raise TimeoutError("tempo limite para acesso à recuperação RAG excedido")
            try:
                if hasattr(self._retriever, "carregar_embeddings") and not getattr(
                    self._retriever,
                    "embeddings_carregados",
                    getattr(self._retriever, "_V", None) is not None,
                ):
                    self._retriever.carregar_embeddings()
                kwargs_busca: dict = {"topico": None, "trace": trace}
                if getattr(getattr(self, "cfg", None), "geracao_modo", "llm") == "qfmds":
                    kwargs_busca["top_k"] = max(int(getattr(self.cfg, "top_k_final", 6) or 6), 16)
                return self._retriever.buscar(
                    _ancorar_pergunta(pergunta, historico),
                    **kwargs_busca,
                )
            finally:
                self._lock.release()

    def _empacotar(
        self,
        pergunta: str,
        hits,
        trace: RetrievalTrace | None = None,
    ):
        limite_raw = getattr(self.cfg, "contexto_orcamento_chars", ORCAMENTO_CARACTERES)
        limite = (
            limite_raw
            if isinstance(limite_raw, int) and not isinstance(limite_raw, bool)
            else ORCAMENTO_CARACTERES
        )
        max_blocos_raw = getattr(self.cfg, "contexto_max_blocos", None)
        max_blocos = (
            max_blocos_raw
            if isinstance(max_blocos_raw, int) and not isinstance(max_blocos_raw, bool)
            else None
        )
        modo_qfmds = getattr(getattr(self, "cfg", None), "geracao_modo", "llm") == "qfmds"
        if modo_qfmds:
            limite = max(limite, 24000)
            max_blocos = max(max_blocos, 16) if max_blocos is not None else 16
        comprimir = False if modo_qfmds else bool(getattr(self.cfg, "contexto_compressao_extrativa", False))
        contexto, blocos = build_context(
            hits,
            limite_caracteres=limite,
            max_blocos=max_blocos,
            pergunta=pergunta,
            comprimir_extrativo=comprimir,
        )
        if trace is not None:
            trace.contexto = [b.chunk_id for b in blocos]
        return contexto, blocos

    def _instrucoes(self, pergunta: str) -> str:
        """Instruções do prompt; adiciona restrição extra apenas com âncora lexical."""
        if consulta_ancora(pergunta):
            return INSTRUCOES + INSTRUCOES_ANCORA
        return INSTRUCOES

    def warmup(self) -> dict:
        """Pré-aquece embeddings, índice BM25 e LLM no boot."""
        marcas: dict = {}
        if self._retriever is None:
            return {"erro": self.erro_indice or "índice RAG indisponível"}
        t0 = time.perf_counter()
        with self._lock:
            if hasattr(self._retriever, "warmup_embeddings"):
                self._retriever.warmup_embeddings()
            elif not getattr(
                self._retriever,
                "embeddings_carregados",
                getattr(self._retriever, "_V", None) is not None,
            ):
                self._retriever.carregar_embeddings()
            marcas["embeddings_s"] = round(time.perf_counter() - t0, 2)
            if hasattr(self._retriever, "warmup_lexical"):
                t_bm = time.perf_counter()
                self._retriever.warmup_lexical()
                marcas["bm25_s"] = round(time.perf_counter() - t_bm, 2)
        t0 = time.perf_counter()
        try:
            self.llm.chat([{"role": "user", "content": "ok"}], max_tokens=1)
            marcas["llm_s"] = round(time.perf_counter() - t0, 2)
        except Exception as e:  # noqa: BLE001 - LLM pode estar fora do ar
            marcas["llm_erro"] = str(e)[:120]
        marcas["total_s"] = round(sum(v for k, v in marcas.items() if k.endswith("_s")), 2)
        return marcas

    def _recuperar_seguro(self, pergunta: str, historico: list[dict] | None = None):
        try:
            return self.recuperar(pergunta, historico, timeout=self.cfg.recuperacao_lock_timeout)
        except TypeError as e:
            if "positional argument" in str(e) or "unexpected keyword" in str(e):
                return self.recuperar(pergunta)
            raise

    def buscar(self, pergunta: str, historico: list[dict] | None = None) -> dict:
        """Recuperação pura, sem LLM."""
        ancorada = _ancorar_pergunta(pergunta, historico)
        hits = self._recuperar_seguro(pergunta, historico)
        contexto, blocos = self._empacotar(pergunta, hits)
        return {
            "pergunta": pergunta,
            "pergunta_ancorada": ancorada,
            "contexto": contexto,
            "n_hits": len(hits),
            "blocos": _fontes(blocos),
            "chunks": [h.como_dict() for h in hits],
        }

    def _obter_cache_respostas(self) -> CacheRespostaExacta:
        cache = getattr(self, "_cache_respostas", None)
        if cache is None:
            cache = criar_cache_resposta_de_cfg(self.cfg)
            self._cache_respostas = cache
        return cache

    def _chave_cache_elegivel(
        self,
        mensagens: list[dict],
        historico: list[dict] | None,
        midia: dict | None,
    ) -> str | None:
        if not requisicao_elegivel_cache(self.cfg, historico, midia):
            return None
        return chave_cache_resposta(mensagens, self.cfg)

    def _consultar_cache_resposta(self, chave: str | None, *, ignorar_cache: bool) -> dict | None:
        if chave is None or ignorar_cache:
            return None
        return self._obter_cache_respostas().consultar(chave)

    def _registrar_cache_resposta(
        self,
        chave: str | None,
        payload: dict,
        *,
        ignorar_cache: bool,
    ) -> None:
        if chave is None:
            return
        self._obter_cache_respostas().registrar(chave, payload, forcar_promocao=ignorar_cache)

    def _preparar_chamada_llm(
        self,
        pergunta: str,
        contexto: str,
        historico: list[dict] | None,
        midia: dict | None,
        *,
        ignorar_cache: bool,
    ) -> tuple[list[dict], str | None, dict | None]:
        n_hist_raw = getattr(self.cfg, "llm_n_historico", 6)
        n_hist = n_hist_raw if isinstance(n_hist_raw, int) and not isinstance(n_hist_raw, bool) else 6
        cpt_raw = getattr(self.cfg, "llm_chars_por_token", 2.8)
        cpt = float(cpt_raw) if isinstance(cpt_raw, (int, float)) and not isinstance(cpt_raw, bool) else 2.8
        mensagens = montar_mensagens(
            pergunta,
            contexto,
            historico,
            self._instrucoes(pergunta),
            n_historico=n_hist,
            midia=midia,
            modo="documental",
            chars_por_token=cpt,
        )
        chave_cache = self._chave_cache_elegivel(mensagens, historico, midia)
        cached = self._consultar_cache_resposta(chave_cache, ignorar_cache=ignorar_cache)
        return mensagens, chave_cache, cached

    def responder_stream(
        self,
        pergunta: str,
        historico=None,
        midia=None,
        *,
        ignorar_cache: bool = False,
    ):
        """Gera resposta em streaming SSE emitindo ``inicio``, ``delta``, ``aviso_guard`` e ``fim``."""
        hits = self._recuperar_seguro(pergunta, historico)
        pergunta_anc = _ancorar_pergunta(pergunta, historico)
        contexto, blocos = self._empacotar(pergunta_anc, hits)
        fontes = _fontes(blocos)

        if not blocos:
            yield {"tipo": "inicio", "n_hits": len(hits), "fontes": [], "contexto_chars": 0}
            yield {
                "tipo": "fim",
                "resposta": SEM_RESPOSTA,
                "selo": "SEM_RESPOSTA",
                "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                "fontes": [],
                "recuperacao": {"n_hits": len(hits), "chunks": [h.como_dict() for h in hits]},
            }
            return

        pergunta_llm = (
            pergunta_anc
            if getattr(getattr(self, "cfg", None), "geracao_modo", "llm") == "qfmds"
            else pergunta
        )
        mensagens, chave_cache, cached = self._preparar_chamada_llm(
            pergunta_llm, contexto, historico, midia, ignorar_cache=ignorar_cache
        )
        if cached is not None:
            yield {"tipo": "inicio", "n_hits": len(hits), "fontes": fontes, "contexto_chars": len(contexto)}
            if cached.get("resposta"):
                yield {"tipo": "delta", "texto": cached["resposta"]}
            yield {"tipo": "fim", **cached}
            return
        yield {"tipo": "inicio", "n_hits": len(hits), "fontes": fontes, "contexto_chars": len(contexto)}

        parcial, sem_lastro_vistos = "", set()
        guard_parcial = CitationGuard(contexto)
        try:
            for pedaco in self.llm.chat_stream(mensagens):
                parcial += pedaco
                yield {"tipo": "delta", "texto": pedaco}
                novos = set(guard_parcial.verificar_parcial(parcial).numeros_sem_lastro)
                if novos - sem_lastro_vistos:
                    sem_lastro_vistos |= novos
                    yield {
                        "tipo": "aviso_guard",
                        "provisorio": True,
                        "numeros_sem_lastro": sorted(sem_lastro_vistos),
                        "aviso": "número sem lastro no contexto até aqui; pode completar nos próximos tokens",
                    }
        except LlmIndisponivel as e:
            log.warning("stream interrompido: %s", e)
            if not parcial:
                yield {
                    "tipo": "fim",
                    "resposta": SEM_RESPOSTA,
                    "selo": "SEM_RESPOSTA",
                    "fontes": fontes,
                    "guard": {
                        "aprovado": False,
                        "numeros_sem_lastro": [],
                        "aviso": f"LLM indisponível: {e}",
                    },
                }
                return
            parcial_limpo = sanitizar_saida_latex(parcial)
            yield {
                "tipo": "fim",
                "resposta": parcial_limpo,
                "selo": "PARCIAL",
                "fontes": fontes,
                "guard": guard_parcial.verificar(parcial_limpo).como_dict(),
            }
            return

        resposta = sanitizar_saida_latex(parcial)
        if eh_recusa(resposta):
            log.info("stream: recusa convertida em SEM_RESPOSTA")
            yield {"tipo": "fim", **_payload_sem_resposta(hits)}
            return
        guard = guard_parcial.verificar(resposta)
        if not guard.aprovado:
            log.warning("stream: guard reprovou: %s", guard.numeros_sem_lastro)
        payload = _payload_documental(resposta, blocos, guard, hits)
        self._registrar_cache_resposta(chave_cache, payload, ignorar_cache=ignorar_cache)
        yield {"tipo": "fim", **payload}

    def responder(
        self,
        pergunta: str,
        historico=None,
        midia=None,
        *,
        ignorar_cache: bool = False,
    ) -> dict:
        hits = self._recuperar_seguro(pergunta, historico)
        pergunta_anc = _ancorar_pergunta(pergunta, historico)
        contexto, blocos = self._empacotar(pergunta_anc, hits)

        if not blocos:
            return _payload_sem_resposta(hits)

        pergunta_llm = (
            pergunta_anc
            if getattr(getattr(self, "cfg", None), "geracao_modo", "llm") == "qfmds"
            else pergunta
        )
        mensagens, chave_cache, cached = self._preparar_chamada_llm(
            pergunta_llm, contexto, historico, midia, ignorar_cache=ignorar_cache
        )
        if cached is not None:
            return cached
        resposta = sanitizar_saida_latex(self.llm.chat(mensagens))
        if eh_recusa(resposta):
            log.info("recusa convertida em SEM_RESPOSTA")
            return _payload_sem_resposta(hits)
        guard = CitationGuard(contexto).verificar(resposta)
        if not guard.aprovado:
            log.warning("guard reprovou: %s", guard.numeros_sem_lastro)

        payload = _payload_documental(resposta, blocos, guard, hits)
        self._registrar_cache_resposta(chave_cache, payload, ignorar_cache=ignorar_cache)
        return payload


_pipeline: RagPipeline | None = None
_lock_pipeline = threading.Lock()


def pipeline() -> RagPipeline:
    """Instância única compartilhada de RagPipeline."""
    global _pipeline
    if _pipeline is None:
        with _lock_pipeline:
            if _pipeline is None:
                _pipeline = RagPipeline()
    return _pipeline
