"""Shim transitório de compatibilidade para ``epidemai.rag.recuperacao.openvino_export`` (ADR-008 Fatia 3)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.rag.recuperacao import openvino_export as _impl

if __name__ == "__main__":
    _impl.main()
elif not TYPE_CHECKING:
    sys.modules[__name__] = _impl
