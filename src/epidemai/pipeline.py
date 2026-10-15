"""
PIPELINE DE RAG
===============
Recupera → monta contexto → chama o LLM → roda o guard de citação.

Este módulo é a razão de o EpidemAI ser um serviço e não uma biblioteca.
A lógica vivia no SRAGBack (`RagService`), o que obrigava o backend a
importar torch e sentence-transformers para responder uma pergunta. Como
serviço, o backend só faz HTTP e não sabe que existe vetor.

Contrato de resposta (inalterado — o frontend e o SRAGFront já dependem
dele, por isso a forma NÃO muda ao virar serviço):

    {
      "resposta": str,
      "selo": "DOCUMENTAL" | "SEM_RESPOSTA",
      "fontes": [{"n": int, "citacao": str}],
      "guard": {"aprovado": bool, "numeros_sem_lastro": [...], "aviso": str},
      "recuperacao": {"n_hits": int, "chunks": [...]}
    }
"""
from __future__ import annotations

import logging
import threading

from .config import Settings, settings
from .context import INSTRUCOES, SEM_RESPOSTA, build_context
from .guard import CitationGuard
from .llm_client import LlmClient, montar_mensagens
from .retrieval import Retriever

log = logging.getLogger(__name__)


class RagPipeline:
    """Estado vivo do serviço: um Retriever, um cliente de LLM, um lock.

    O lock não é decorativo. O Retriever segura uma conexão sqlite3 e um
    numpy de embeddings; o sqlite3 é thread-affine e o numpy não é
    thread-safe para escrita. Sem o lock, duas requisições simultâneas
    corrompem a leitura.
    """

    def __init__(self, cfg: Settings | None = None, carregar_modelo: bool = False):
        self.cfg = cfg or settings
        self.indice_ok = False
        self.erro_indice: str | None = None
        self.llm = LlmClient(self.cfg)
        self._lock = threading.Lock()
        self._retriever: Retriever | None = None
        try:
            # sem modelo no start: o /health não deve pagar ~30 s de carga.
            # Os embeddings entram no primeiro /perguntar.
            self._retriever = Retriever(self.cfg, carregar_modelo=carregar_modelo)
            self.indice_ok = True
        except Exception as e:  # noqa: BLE001 - índice ausente não derruba o serviço
            self.erro_indice = str(e)
            log.warning("índice RAG indisponível: %s", e)

    # ---------- status ----------
    def llm_disponivel(self) -> bool:
        return self.llm.disponivel()

    def status(self) -> dict:
        """Mesma forma que o SRAGFront consome via /api/chat/status."""
        return {
            "llm_disponivel": self.llm_disponivel(),
            "indice_carregado": self.indice_ok,
            "embedding_model": self.cfg.embedding_model,
            "cross_encoder_model": self.cfg.cross_encoder_model,
            "rerank": self.cfg.rerank_enabled,
            "fusao": self.cfg.fusao,
        }

    # ---------- recuperação ----------
    def recuperar(self, pergunta: str):
        if self._retriever is None:
            raise RuntimeError(self.erro_indice or "índice RAG indisponível")
        with self._lock:
            if self._retriever._V is None:
                self._retriever.carregar_embeddings()
            return self._retriever.buscar(pergunta)

    def buscar(self, pergunta: str) -> dict:
        """Recuperação pura, sem LLM. Para depurar o ranking isoladamente."""
        hits = self.recuperar(pergunta)
        contexto, blocos = build_context(hits)
        return {
            "pergunta": pergunta,
            "contexto": contexto,
            "n_hits": len(hits),
            "blocos": [{"n": i + 1, "citacao": b.citacao} for i, b in enumerate(blocos)],
            "chunks": [h.como_dict() for h in hits],
        }

    # ---------- pipeline completo ----------
    def responder(self, pergunta: str, historico=None) -> dict:
        hits = self.recuperar(pergunta)
        contexto, blocos = build_context(hits)

        if not blocos:
            # RN06: abaixo do limiar a resposta é "não encontrei", nunca uma
            # resposta do modelo sem lastro no corpus.
            #
            # n_hits é len(hits), coerente com o ramo DOCUMENTAL abaixo. Antes
            # era 0 fixo, o que contradizia `chunks` vir preenchido — hits
            # existem, só que nenhum passou do limiar de contexto.
            return {
                "resposta": SEM_RESPOSTA,
                "selo": "SEM_RESPOSTA",
                "fontes": [],
                "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                "recuperacao": {"n_hits": len(hits),
                                "chunks": [h.como_dict() for h in hits]},
            }

        mensagens = montar_mensagens(pergunta, contexto, historico, INSTRUCOES)
        resposta = self.llm.chat(mensagens)
        guard = CitationGuard(contexto).verificar(resposta)

        if not guard.aprovado:
            # o guard NÃO reescreve a resposta: marca e deixa o usuário ver
            log.warning("guard reprovou: %s", guard.numeros_sem_lastro)

        return {
            "resposta": resposta,
            "selo": "DOCUMENTAL",
            "fontes": [{"n": i + 1, "citacao": b.citacao}
                       for i, b in enumerate(blocos)],
            "guard": guard.como_dict(),
            "recuperacao": {"n_hits": len(hits),
                            "chunks": [h.como_dict() for h in hits]},
        }


_pipeline: RagPipeline | None = None
_lock_pipeline = threading.Lock()


def pipeline() -> RagPipeline:
    """Instância única do processo — o Retriever não é recriável por request."""
    global _pipeline
    if _pipeline is None:
        with _lock_pipeline:
            if _pipeline is None:
                _pipeline = RagPipeline()
    return _pipeline