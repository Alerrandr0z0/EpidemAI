"""Shim transitório de compatibilidade para ``epidemai.consultas.catalogo`` (ADR-008 Fatia 4)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.consultas import catalogo as _impl

if TYPE_CHECKING:
    from epidemai.consultas.catalogo import (
        CODIGOS as CODIGOS,
        Catalogo as Catalogo,
        ConsultaExternaIndisponivel as ConsultaExternaIndisponivel,
        Fechado as Fechado,
        Operacao as Operacao,
        Parametro as Parametro,
        Planejamento as Planejamento,
        Primitivo as Primitivo,
        executar as executar,
        planejar as planejar,
    )
else:
    sys.modules[__name__] = _impl
