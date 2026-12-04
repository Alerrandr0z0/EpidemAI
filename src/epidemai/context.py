"""Shim transitório de compatibilidade para ``epidemai.rag.geracao.contexto`` (ADR-008 Fatia 3)."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from epidemai.rag.geracao import contexto as _impl

if TYPE_CHECKING:
    from epidemai.rag.geracao.contexto import (
        CHARS_POR_TOKEN as CHARS_POR_TOKEN,
        ContextBlock as ContextBlock,
        INSTRUCOES as INSTRUCOES,
        INSTRUCOES_ANCORA as INSTRUCOES_ANCORA,
        MIN_FRASE_RESIDUAL as MIN_FRASE_RESIDUAL,
        MIN_SOBRA_RESIDUAL as MIN_SOBRA_RESIDUAL,
        MIN_TRECHO_RESIDUAL as MIN_TRECHO_RESIDUAL,
        ORCAMENTO_CARACTERES as ORCAMENTO_CARACTERES,
        SCORE_MINIMO as SCORE_MINIMO,
        SEM_RESPOSTA as SEM_RESPOSTA,
        TETO_CARACTERES as TETO_CARACTERES,
        _ABREVIACAO as _ABREVIACAO,
        _FIM_DE_FRASE as _FIM_DE_FRASE,
        _fechar_na_frase as _fechar_na_frase,
        build_context as build_context,
        formatar_citacao as formatar_citacao,
        sanitizar_saida_latex as sanitizar_saida_latex,
    )
else:
    sys.modules[__name__] = _impl
