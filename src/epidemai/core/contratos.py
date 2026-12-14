"""Contratos de dados e DTOs base compartilhados em ``epidemai.core``."""
from __future__ import annotations

from typing import Any, Literal, TypedDict

SeloEpistemico = Literal["DOCUMENTAL", "DADO_PARCIAL", "PARCIAL", "WEB", "SEM_RESPOSTA"]


class FonteDict(TypedDict):
    n: int
    citacao: str
    pagina: int | None
    trecho: str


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


__all__ = ["FonteDict", "SeloEpistemico", "criar_envelope_resposta"]
