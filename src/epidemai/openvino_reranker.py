"""Shim transitório de compatibilidade para ``epidemai.rag.recuperacao.openvino_reranker`` (ADR-008 Fatia 3)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.rag.recuperacao import openvino_reranker as _impl

if not TYPE_CHECKING:
    sys.modules[__name__] = _impl
