"""Canonização de bordas de spans textuais para o NLU unificado."""

from __future__ import annotations

import unicodedata

from .contrato_nlu_unificado import EntradaNLU, Trecho


def _eh_borda_descartavel(caractere: str) -> bool:
    return caractere.isspace() or unicodedata.category(caractere).startswith("P")


def _texto_da_fonte(entrada: EntradaNLU, fonte: str) -> str:
    if fonte == "pergunta":
        return entrada.pergunta
    if fonte.startswith("historico:"):
        indice = int(fonte.split(":", 1)[1])
        if 0 <= indice < len(entrada.historico):
            return entrada.historico[indice]
    raise ValueError(f"fonte inexistente na entrada: {fonte}")


def normalizar_trecho(entrada: EntradaNLU, trecho: Trecho) -> Trecho:
    """Remove espaços e pontuação apenas das bordas do trecho, sem expandir."""
    texto_fonte = _texto_da_fonte(entrada, trecho.fonte)
    if trecho.fim > len(texto_fonte) or texto_fonte[trecho.inicio : trecho.fim] != trecho.texto:
        raise ValueError("trecho inconsistente com o texto da fonte")

    inicio, fim = trecho.inicio, trecho.fim
    while inicio < fim and _eh_borda_descartavel(texto_fonte[inicio]):
        inicio += 1
    while fim > inicio and _eh_borda_descartavel(texto_fonte[fim - 1]):
        fim -= 1

    if fim <= inicio:
        return trecho
    if inicio == trecho.inicio and fim == trecho.fim:
        return trecho
    return Trecho(fonte=trecho.fonte, inicio=inicio, fim=fim, texto=texto_fonte[inicio:fim])


def trecho_canonico(entrada: EntradaNLU, trecho: Trecho) -> bool:
    """Retorna True se o trecho já estiver sem espaço ou pontuação nas bordas."""
    normalizado = normalizar_trecho(entrada, trecho)
    return normalizado.inicio == trecho.inicio and normalizado.fim == trecho.fim


def chave_canonica(entrada: EntradaNLU, trecho: Trecho) -> tuple[str, int, int]:
    """Chave (fonte, inicio, fim) após canonização das bordas."""
    normalizado = normalizar_trecho(entrada, trecho)
    return (normalizado.fonte, normalizado.inicio, normalizado.fim)
