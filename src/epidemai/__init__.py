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
    python -m uvicorn epidemai.http.api:app --port 8002
    # ou pelo alias público compatível: python -m uvicorn epidemai.api:app --port 8002
"""

__version__ = "0.2.0"

from importlib import import_module

_EXPORTS = {
    "Settings": "core.config",
    "settings": "core.config",
    "ContextBlock": "rag.geracao.contexto",
    "build_context": "rag.geracao.contexto",
    "CitationGuard": "rag.geracao.guard",
    "GuardVerdict": "rag.geracao.guard",
    "LlmClient": "rag.geracao.llm_client",
    "LlmIndisponivel": "rag.geracao.llm_client",
    "RagPipeline": "rag.pipeline",
    "Retriever": "rag.recuperacao.retriever",
    "SearchHit": "rag.recuperacao.retriever",
}


def __getattr__(name: str):
    """Resolve exports sem inicializar o RAG ao importar o pacote.

    A factory deve ser importada de ``epidemai.pipeline``; no pacote,
    ``pipeline`` designa somente o submódulo, sem sombra por reexport.
    """
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{module_name}", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))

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
    "settings",
]
