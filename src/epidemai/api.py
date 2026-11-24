"""Alias público de compatibilidade para ``epidemai.http.api`` (ADR-008 Fatia 5)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.http import api as _impl

if TYPE_CHECKING:
    from epidemai.http.api import (
        Imagem as Imagem,
        Mensagem as Mensagem,
        Requisicao as Requisicao,
        RequisicaoDeepsearch as RequisicaoDeepsearch,
        app as app,
        buscar as buscar,
        criar_app as criar_app,
        deepsearch_responder as deepsearch_responder,
        deepsearch_stream as deepsearch_stream,
        exige_indice as exige_indice,
        exige_searxng as exige_searxng,
        health as health,
        obter_servico_consultas as obter_servico_consultas,
        perguntar as perguntar,
        perguntar_stream as perguntar_stream,
        router as router,
        servir as servir,
        status as status,
    )
else:
    sys.modules[__name__] = _impl
