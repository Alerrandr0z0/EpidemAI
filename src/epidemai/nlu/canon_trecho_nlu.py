"""Canonização de bordas de spans textuais para o NLU unificado."""

from __future__ import annotations

import re
import unicodedata

from .contrato_nlu_unificado import EntradaNLU, Trecho

_VERBOS_COMANDO_V6 = (
    "solicita-se a juntada de",
    "precisamos saber",
    "gostaria de saber",
    "preciso saber",
    "quero saber",
    "requisita-se",
    "solicita-se",
    "solicite-se",
    "autue-se",
    "requer-se",
    "apure-se",
    "junte-se",
    "certifique",
    "verifique",
    "obtenha",
    "extraia",
    "informe",
    "levante",
    "apure",
    "veja",
)

_REGEX_PONTE_COMA_V6 = re.compile(
    r"^(?:com base (?:nisso|nessa [^,]{1,35}|nesse [^,]{1,35}|no ranking|nos (?:dois|três) [^,]{1,25})|"
    r"a partir (?:disso|dessa [^,]{1,35}|desse [^,]{1,35}|desses [^,]{1,35}|dos (?:dois|três) [^,]{1,25})|"
    r"cruzando (?:ambos|essas duas séries|os dois [^,]{1,25})|"
    r"combinando (?:ambos|os (?:dois|três) [^,]{1,25})|"
    r"somando (?:ambas|as (?:duas|três) [^,]{1,25})|"
    r"juntando (?:ambos|os dois [^,]{1,25})|"
    r"sobre (?:tal universo|essa [^,]{1,35}|esse [^,]{1,35})|"
    r"dentro desse (?:total|grupo|recorte|universo)|"
    r"usando (?:essa|esse|ambos) [^,]{1,30}|quanto a el[ea]s),\s+",
    re.IGNORECASE,
)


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


def _construir_trecho_valido(entrada: EntradaNLU, inicio: int, fim: int) -> Trecho | None:
    if not (0 <= inicio < fim <= len(entrada.pergunta)):
        return None
    texto = entrada.pergunta[inicio:fim]
    if not texto.strip():
        return None
    candidato = normalizar_trecho(entrada, Trecho(fonte="pergunta", inicio=inicio, fim=fim, texto=texto))
    return candidato if trecho_canonico(entrada, candidato) else None


def _sanear_regra_verbo(entrada: EntradaNLU, trecho: Trecho, prev_fim: int) -> Trecho:
    """Expande a borda esquerda do trecho para incluir verbo de comando canônico v6 no gap."""
    gap = entrada.pergunta[prev_fim:trecho.inicio]
    gap_sem_dir = gap.rstrip()
    if not gap_sem_dir or len(gap) == len(gap_sem_dir):
        return trecho
    gap_low = gap_sem_dir.lower()
    for verbo in _VERBOS_COMANDO_V6:
        if not gap_low.endswith(verbo):
            continue
        pos_v = prev_fim + len(gap_sem_dir) - len(verbo)
        if pos_v > prev_fim and entrada.pergunta[pos_v - 1].isalnum():
            continue
        candidato = _construir_trecho_valido(entrada, pos_v, trecho.fim)
        if candidato is not None and candidato.inicio >= prev_fim:
            return candidato
    return trecho


_REGEX_PREAMBULO_V6 = re.compile(
    r"^(?:(?:ol[áa]|bom dia|boa tarde|boa noite)[,!]?\s+|(?:por gentileza|por favor)[,]?\s+)+",
    re.IGNORECASE,
)


def _sanear_regra_ponte(entrada: EntradaNLU, trecho: Trecho) -> Trecho:
    """Remove sintagma-ponte curto seguido de vírgula no início do trecho."""
    match = _REGEX_PONTE_COMA_V6.match(trecho.texto)
    if not match:
        return trecho
    candidato = _construir_trecho_valido(entrada, trecho.inicio + match.end(), trecho.fim)
    return candidato if candidato is not None else trecho


def _sanear_regra_preambulo(entrada: EntradaNLU, trecho: Trecho, prev_fim: int = 0) -> Trecho:
    """Remove saudação ou expressão de cortesia inicial quando o trecho inicia na origem."""
    if prev_fim != 0 or trecho.inicio != 0 or trecho.fonte != "pergunta":
        return trecho
    match = _REGEX_PREAMBULO_V6.match(trecho.texto)
    if not match:
        return trecho
    candidato = _construir_trecho_valido(entrada, trecho.inicio + match.end(), trecho.fim)
    return candidato if candidato is not None else trecho


def trecho_saneado_v6(entrada: EntradaNLU, trecho: Trecho, prev_fim: int = 0) -> bool:
    """Retorna True se o trecho for canônico e invariante às regras de ponte, verbo e preâmbulo."""
    return (
        trecho_canonico(entrada, trecho)
        and _sanear_regra_ponte(entrada, trecho) == trecho
        and _sanear_regra_verbo(entrada, trecho, prev_fim) == trecho
        and _sanear_regra_preambulo(entrada, trecho, prev_fim) == trecho
    )
