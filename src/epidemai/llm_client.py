"""Shim transitório de compatibilidade para ``epidemai.rag.geracao.llm_client`` (ADR-008 Fatia 3)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.rag.geracao import llm_client as _impl

if not TYPE_CHECKING:
    sys.modules[__name__] = _impl
