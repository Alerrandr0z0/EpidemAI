"""Shim transitório de compatibilidade para ``epidemai.consultas.orquestrador`` (ADR-008 Fatia 4)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.consultas import orquestrador as _impl

if TYPE_CHECKING:
    from epidemai.consultas.orquestrador import (
        ServicoConsultas as ServicoConsultas,
        _b64 as _b64,
        _decode as _decode,
        _documental_direto as _documental_direto,
        _envelope as _envelope,
        _json as _json,
        _qualidade as _qualidade,
    )
else:
    sys.modules[__name__] = _impl
