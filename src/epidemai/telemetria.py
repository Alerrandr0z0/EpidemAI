"""Shim transitório de compatibilidade para ``epidemai.core.telemetria`` (ADR-008 Fatia 2)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.core import telemetria as _impl

if TYPE_CHECKING:
    from epidemai.core.telemetria import (
        _arquivo as _arquivo,
        _lock as _lock,
        _registrar as _registrar,
        _sais as _sais,
        _sal_efetivo as _sal_efetivo,
        hash_mensagem as hash_mensagem,
        log as log,
        registrar as registrar,
        registrar_span_otel as registrar_span_otel,
        settings as settings,
        span_otel as span_otel,
    )
else:
    sys.modules[__name__] = _impl
