from typing import get_type_hints

from epidemai.rag.geracao.llm_client import LlmClient


def test_assinatura_de_chat_resolve_anotacoes():
    assert "deadline" in get_type_hints(LlmClient.chat)
