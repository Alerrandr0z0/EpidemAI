from typing import get_type_hints

from epidemai.llm_client import LlmClient


def test_assinatura_de_ferramenta_resolve_anotacoes():
    assert "tool_choice" in get_type_hints(LlmClient.completar_tool)
