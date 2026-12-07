"""Contratos de dados e DTOs base compartilhados em ``epidemai.core``."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypedDict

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


def criar_envelope_resposta(
    resposta: str,
    *,
    selo: SeloEpistemico,
    rota: str | None = None,
    motivo: str | None = None,
    fontes: list[FonteDict] | None = None,
    aviso: str = "",
) -> dict[str, Any]:
    """Constrói o envelope padrão de resposta/recusa do EpidemAI."""
    payload: dict[str, Any] = {
        "resposta": resposta,
        "selo": selo,
        "fontes": list(fontes or []),
        "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": aviso},
    }
    if rota is not None:
        payload["rota"] = rota
    if motivo is not None:
        payload["motivo"] = motivo
    return payload


__all__ = ["FonteDict", "GuardDict", "MensagemChat", "SeloEpistemico", "criar_envelope_resposta"]
