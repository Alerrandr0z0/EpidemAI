"""Shim transitório de compatibilidade para ``epidemai.rag.geracao.guard`` (ADR-008 Fatia 3)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.rag.geracao import guard as _impl

if TYPE_CHECKING:
    from epidemai.rag.geracao.guard import (
        CitationGuard as CitationGuard,
        GuardVerdict as GuardVerdict,
        NUMERO as NUMERO,
        REFERENCIA as REFERENCIA,
        UNIDADE as UNIDADE,
    )
else:
    sys.modules[__name__] = _impl
