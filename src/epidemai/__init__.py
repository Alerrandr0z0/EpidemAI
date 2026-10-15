"""
epidemai — serviço de RAG para vigilância epidemiológica.

Separação de responsabilidades (revista em 2026-10-15):

  epidemai/ ......... SERVIÇO HTTP. Indexa, recupera, monta contexto, chama
                     o LLM e roda o guard. Fala com o cliente por
                     /perguntar, não por import.
  SRAGBack .......... expõe POST /api/chat, que é um proxy do EpidemAI.
                     NÃO importa esta lib e NÃO carrega torch.
  SRAGFront ......... consome a API, nada de ML no browser.

O LLM (gemma-4-E2B via LiteRT-LM) NÃO é responsabilidade desta lib. O
serviço fala com ele em :8081 por HTTP. Aqui só entra texto já recuperado.

Rodar o serviço:
    python -m uvicorn epidemai.api:app --port 8002
"""

__version__ = "0.2.0"

from .config import Settings, settings
from .context import ContextBlock, build_context
from .guard import CitationGuard, GuardVerdict
from .llm_client import LlmClient, LlmIndisponivel
from .pipeline import RagPipeline, pipeline
from .retrieval import Retriever, SearchHit

__all__ = [
    "CitationGuard",
    "ContextBlock",
    "GuardVerdict",
    "LlmClient",
    "LlmIndisponivel",
    "RagPipeline",
    "Retriever",
    "SearchHit",
    "Settings",
    "build_context",
    "pipeline",
    "settings",
]