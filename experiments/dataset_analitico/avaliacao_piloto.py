"""Métricas exploratórias conservadoras sobre alvos NLU, não validação clínica."""
from collections import Counter
from math import sqrt
from typing import Any

from pydantic import ValidationError

from .exportacao import AlvoSemantico


def intervalo_wilson(sucessos: int, total: int) -> tuple[float, float] | None:
    if total < 0 or sucessos < 0 or sucessos > total:
        raise ValueError("contagens inválidas")
    if total == 0:
        return None
    z = 1.959963984540054
    proporcao = sucessos / total
    denominador = 1 + z * z / total
    centro = (proporcao + z * z / (2 * total)) / denominador
    margem = z * sqrt(proporcao * (1 - proporcao) / total + z * z / (4 * total**2)) / denominador
    return max(0.0, centro - margem), min(1.0, centro + margem)


def _assinatura(alvo: AlvoSemantico) -> dict[str, Any]:
    # A redação da pergunta não tem gabarito literal único; sua qualidade exige revisão humana.
    valor = alvo.model_dump(mode="json")
    valor.pop("esclarecimento")
    return valor


def avaliar(esperados: list[tuple[str, dict]], previsoes: dict[str, Any]) -> dict[str, Any]:
    ids = [ident for ident, _ in esperados]
    if len(ids) != len(set(ids)) or set(previsoes) - set(ids):
        raise ValueError("IDs duplicados ou previsões desconhecidas")
    contagem = Counter()
    matriz: dict[str, Counter] = {}
    for ident, esperado_bruto in esperados:
        esperado = AlvoSemantico.model_validate(esperado_bruto)
        try:
            previsto = AlvoSemantico.model_validate(previsoes.get(ident))
        except (ValidationError, TypeError, ValueError):
            contagem["falhas"] += 1
            matriz.setdefault(esperado.decisao, Counter())["falha"] += 1
            continue
        matriz.setdefault(esperado.decisao, Counter())[previsto.decisao] += 1
        correto = _assinatura(previsto) == _assinatura(esperado)
        contagem["decisao_correta"] += previsto.decisao == esperado.decisao
        contagem["alvo_estrutural_correto"] += correto
        if previsto.decisao == "executar":
            contagem["executadas"] += 1
            contagem["erros_entre_executadas"] += not correto
    total = len(esperados)
    executadas = contagem["executadas"]
    return {
        "total": total,
        "falhas": contagem["falhas"],
        "executadas": executadas,
        "decisao_correta": contagem["decisao_correta"],
        "alvo_estrutural_correto": contagem["alvo_estrutural_correto"],
        "erros_entre_executadas": contagem["erros_entre_executadas"],
        "cobertura": executadas / total if total else None,
        "risco_entre_executadas": contagem["erros_entre_executadas"] / executadas if executadas else None,
        "intervalo_risco_95": intervalo_wilson(contagem["erros_entre_executadas"], executadas),
        "intervalo_cobertura_95": intervalo_wilson(executadas, total),
        "matriz_decisoes": {k: dict(v) for k, v in matriz.items()},
        "clareza_texto_avaliada": False,
        "aviso": "Comparação estrutural exata é conservadora; intervalos Wilson pressupõem observações independentes, o que famílias relacionadas podem violar. Não certifica correção clínica.",
    }
