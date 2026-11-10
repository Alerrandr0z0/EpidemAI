"""Intervalo de Wilson e dimensionamento conservador por classe.

Não lê corpus, rede ou arquivos. Serve ao protocolo estatístico da avaliação
complementar; a unidade de contagem é decisão independente, não paráfrase.
"""

from __future__ import annotations

import math

Z_95 = 1.959963984540054


def _validar_z(z: float) -> None:
    if isinstance(z, bool) or not isinstance(z, (int, float)):
        raise ValueError("z deve ser numérico")
    if not math.isfinite(z) or z <= 0:
        raise ValueError("z deve ser finito e positivo")


def _validar_contagens(acertos: int, total: int) -> None:
    if isinstance(acertos, bool) or not isinstance(acertos, int):
        raise ValueError("acertos deve ser inteiro")
    if isinstance(total, bool) or not isinstance(total, int):
        raise ValueError("total deve ser inteiro")
    if total <= 0:
        raise ValueError("total deve ser positivo")
    if acertos < 0 or acertos > total:
        raise ValueError("acertos deve estar entre 0 e total")


def intervalo_wilson(
    acertos: int,
    total: int,
    *,
    z: float = Z_95,
) -> tuple[float, float]:
    """Intervalo de Wilson bilateral para uma proporção observada."""
    _validar_contagens(acertos, total)
    _validar_z(z)

    proporcao = acertos / total
    denominador = 1 + z * z / total
    centro = (proporcao + z * z / (2 * total)) / denominador
    meia_largura = (
        z
        * math.sqrt(proporcao * (1 - proporcao) / total + z * z / (4 * total * total))
        / denominador
    )
    return max(0.0, centro - meia_largura), min(1.0, centro + meia_largura)


def _meia_largura_maxima(total: int, z: float) -> float:
    return max(
        (superior - inferior) / 2
        for acertos in range(total + 1)
        for inferior, superior in (intervalo_wilson(acertos, total, z=z),)
    )


def tamanho_conservador(*, margem: float = 0.05, z: float = Z_95) -> int:
    """Menor total cuja meia largura máxima de Wilson não excede ``margem``.

    A meia largura é maximizada sobre todas as contagens possíveis de 0 a
    ``total``, não apenas sobre a proporção 0,5.
    """
    if isinstance(margem, bool) or not isinstance(margem, (int, float)):
        raise ValueError("margem deve ser numérica")
    if not math.isfinite(margem) or not 0 < margem < 1:
        raise ValueError("margem deve estar entre 0 e 1")
    _validar_z(z)

    total = 1
    while _meia_largura_maxima(total, z) > margem:
        total += 1
    return total
