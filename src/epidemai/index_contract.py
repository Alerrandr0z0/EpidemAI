"""Shim transitório de compatibilidade para ``epidemai.rag.contrato_indice`` (ADR-008 Fatia 3)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.rag import contrato_indice as _impl

if TYPE_CHECKING:
    from epidemai.rag.contrato_indice import (
        CONTEXT_FORMAT_VERSION as CONTEXT_FORMAT_VERSION,
        FICHAS as FICHAS,
        IndexIdentity as IndexIdentity,
        IndexIncompativel as IndexIncompativel,
        SCHEMA_VERSION as SCHEMA_VERSION,
        SECOES_SEM_CAPITULO as SECOES_SEM_CAPITULO,
        _CONDICAO_POR_CAPITULO as _CONDICAO_POR_CAPITULO,
        _validar_estrutura_identidade as _validar_estrutura_identidade,
        _validar_proveniencia_identidade as _validar_proveniencia_identidade,
        calcular_corpus_hash as calcular_corpus_hash,
        gravar_identidade as gravar_identidade,
        ler_identidade as ler_identidade,
        montar_contexto as montar_contexto,
        validar_indice as validar_indice,
    )
else:
    sys.modules[__name__] = _impl
