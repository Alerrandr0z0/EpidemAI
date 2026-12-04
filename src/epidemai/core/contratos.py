"""Contratos de dados e DTOs base compartilhados em ``epidemai.core``."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict

SeloEpistemico = Literal["DOCUMENTAL", "DADO_PARCIAL", "PARCIAL", "WEB", "SEM_RESPOSTA"]


class FonteDict(TypedDict):
    n: int
    citacao: str
    pagina: int | None
    trecho: str


class GuardDict(TypedDict):
    aprovado: bool
    numeros_sem_lastro: list[str]
    aviso: str


@dataclass(frozen=True, slots=True)
class MensagemChat:
    role: Literal["user", "assistant"]
    content: str


__all__ = ["FonteDict", "GuardDict", "MensagemChat", "SeloEpistemico"]
