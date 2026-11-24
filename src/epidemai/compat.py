"""Shim transitório de compatibilidade para ``epidemai.rag.recuperacao.compat`` (ADR-008 Fatia 3)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.rag.recuperacao import compat as _impl

if TYPE_CHECKING:
    from epidemai.rag.recuperacao.compat import (
        _get_extended_attention_mask as _get_extended_attention_mask,
        _reconstruir_buffers_nao_persistentes as _reconstruir_buffers_nao_persistentes,
        aplicar_shims as aplicar_shims,
        consertar_gte as consertar_gte,
    )
else:
    sys.modules[__name__] = _impl
