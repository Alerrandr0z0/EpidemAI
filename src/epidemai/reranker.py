"""Shim transitório de compatibilidade para ``epidemai.rag.recuperacao.reranker`` (ADR-008 Fatia 3)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.rag.recuperacao import reranker as _impl

if TYPE_CHECKING:
    from epidemai.rag.recuperacao.reranker import (
        criar_cross_encoder as criar_cross_encoder,
        log as log,
    )
else:
    sys.modules[__name__] = _impl
