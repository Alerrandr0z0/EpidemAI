"""Shim transitório de compatibilidade para ``epidemai.core.config`` (ADR-008 Fatia 2)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.core import config as _impl

if TYPE_CHECKING:
    from epidemai.core.config import (
        RAIZ as RAIZ,
        Settings as Settings,
        _bool as _bool,
        _float as _float,
        _int as _int,
        _obter_caminho_srag_db as _obter_caminho_srag_db,
        _path_ou_none as _path_ou_none,
        settings as settings,
    )
else:
    sys.modules[__name__] = _impl
