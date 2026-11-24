"""Shim transitório de compatibilidade para ``epidemai.rag.deepsearch`` (ADR-008 Fatia 3)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.rag import deepsearch as _impl

if not TYPE_CHECKING:
    sys.modules[__name__] = _impl
