"""
epidemai — infraestrutura de RAG agêntico para vigilância epidemiológica.

Separação de responsabilidades (decidida 2026-10-15):

  epidemai/ ......... indexação, recuperação, avaliação, composição de contexto
  SRAGBack .......... expõe POST /api/chat, fino, importando esta lib
  SRAGFront ......... consome a API, nada de ML no browser

O LLM (gemma-4-E2B via LiteRT-LM) NÃO é responsabilidade desta lib. O
backend fala com ele em :8081. Aqui só entra texto já recuperado.
"""

__version__ = "0.1.0"

from .config import Settings, settings
from .retrieval import Retriever, SearchHit
from .context import build_context, ContextBlock
from .guard import CitationGuard, GuardVerdict

__all__ = [
    "Settings",
    "settings",
    "Retriever",
    "SearchHit",
    "build_context",
    "ContextBlock",
    "CitationGuard",
    "GuardVerdict",
]
