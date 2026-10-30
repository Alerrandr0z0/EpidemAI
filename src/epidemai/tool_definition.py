"""Definição de ferramentas para OpenAI Tool Calling baseadas em QuerySpec."""
from __future__ import annotations

from typing import Any

from epidemai.query_spec import QuerySpec


def obter_tool_definition_srag() -> dict[str, Any]:
    """Retorna a definição formal da ferramenta consultar_dados_srag compatível com OpenAI Tool Calling."""
    schema = QuerySpec.model_json_schema()
    return {
        "type": "function",
        "function": {
            "name": "consultar_dados_srag",
            "description": (
                "Consulta indicadores epidemiológicos agregados e séries temporais de SRAG em Mossoró (2020-2025). "
                "Calcula métricas como casos notificados, confirmados, óbitos, internações em UTI, "
                "suporte ventilatório e taxas de letalidade oficial (óbitos/encerrados), aplicando "
                "filtros por tempo epidemiológico (ano_epi), território (bairros oficiais), sexo, gravidade e idades."
            ),
            "parameters": schema,
        },
    }


__all__ = ["obter_tool_definition_srag"]
