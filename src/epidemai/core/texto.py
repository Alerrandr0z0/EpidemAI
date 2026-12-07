"""Utilitários puros de normalização de texto (sem dependências externas)."""
from __future__ import annotations

import unicodedata


def remover_acentos(texto: str) -> str:
    """Remove diacríticos Unicode preservando caracteres ASCII."""
    return "".join(
        ch for ch in unicodedata.normalize("NFD", texto) if unicodedata.category(ch) != "Mn"
    )


def normalizar_texto(texto: str) -> str:
    """Normaliza para minúsculas sem acentos e sem espaços extras nas bordas."""
    return remover_acentos(texto).lower().strip()


__all__ = ["normalizar_texto", "remover_acentos"]
