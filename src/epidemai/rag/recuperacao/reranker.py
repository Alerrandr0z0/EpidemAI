"""Fábrica única de cross-encoders usada por retrieval e deepsearch."""
from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)


def criar_cross_encoder(
    nome: str,
    *,
    trust_remote: bool = False,
    max_length: int = 0,
    dtype: str = "",
) -> Any:
    """CrossEncoder com janela real, dtype explícito e compat transformers-5."""
    from sentence_transformers import CrossEncoder

    if trust_remote:
        from .compat import aplicar_shims
        aplicar_shims()
    extra: dict[str, Any] = {"max_length": max_length} if max_length else {}
    if dtype:
        extra["model_kwargs"] = {"dtype": dtype}
    ce = CrossEncoder(nome, trust_remote_code=trust_remote, **extra)
    mpe = getattr(getattr(ce, "model", None), "config", None)
    mpe = getattr(mpe, "max_position_embeddings", 0) or 0
    atual = (getattr(ce, "max_seq_length", None)
             or getattr(ce, "max_length", None) or 0)
    if mpe and atual > mpe - 2:
        log.info("cross-encoder %s: janela %d -> %d (janela real)", nome, atual, mpe - 2)
        if hasattr(type(ce), "max_seq_length"):
            ce.max_seq_length = mpe - 2
        else:
            ce.max_length = mpe - 2
    if "gte-multilingual" in nome:
        from .compat import consertar_gte
        consertar_gte(ce.model)
    return ce
