"""Fábrica única de cross-encoders usada por retrieval e deepsearch."""
from __future__ import annotations

import logging
import threading
from typing import Any

log = logging.getLogger(__name__)
_CE_LOCK = threading.Lock()
_CE_CACHE: dict[tuple[str, bool, int, str], Any] = {}
_OV_LOCK = threading.Lock()
_OV_CACHE: dict[tuple[str, str, int, int, int, str, str, bool], Any] = {}


def criar_cross_encoder(
    nome: str,
    *,
    trust_remote: bool = False,
    max_length: int = 0,
    dtype: str = "",
) -> Any:
    """CrossEncoder com janela real, dtype explícito e compat transformers-5."""
    from sentence_transformers import CrossEncoder

    if trust_remote:
        from .compat import aplicar_shims
        aplicar_shims()
    extra: dict[str, Any] = {"max_length": max_length} if max_length else {}
    if dtype:
        extra["model_kwargs"] = {"dtype": dtype}
    ce = CrossEncoder(nome, trust_remote_code=trust_remote, **extra)
    mpe = getattr(getattr(ce, "model", None), "config", None)
    mpe = getattr(mpe, "max_position_embeddings", 0) or 0
    atual = (getattr(ce, "max_seq_length", None)
             or getattr(ce, "max_length", None) or 0)
    if mpe and atual > mpe - 2:
        log.info("cross-encoder %s: janela %d -> %d (janela real)", nome, atual, mpe - 2)
        if hasattr(type(ce), "max_seq_length"):
            ce.max_seq_length = mpe - 2
        else:
            ce.max_length = mpe - 2
    if "gte-multilingual" in nome:
        from .compat import consertar_gte
        consertar_gte(ce.model)
    return ce


def obter_cross_encoder_compartilhado(
    nome: str,
    *,
    trust_remote: bool = False,
    max_length: int = 0,
    dtype: str = "",
    torch_threads: int = 0,
) -> Any:
    """Cache de processo para evitar duas cópias do CrossEncoder na RAM."""
    chave = (nome, bool(trust_remote), int(max_length), str(dtype or ""))
    with _CE_LOCK:
        if chave not in _CE_CACHE:
            if torch_threads > 0:
                import torch
                torch.set_num_threads(torch_threads)
            _CE_CACHE[chave] = criar_cross_encoder(
                nome,
                trust_remote=trust_remote,
                max_length=max_length,
                dtype=dtype,
            )
        return _CE_CACHE[chave]


def obter_openvino_reranker_compartilhado(cfg: Any) -> Any:
    """Cache de processo para OpenVinoReranker compartilhado entre Retriever e DeepSearch."""
    from .openvino_reranker import OpenVinoReranker

    ordenar_comprimento = bool(getattr(cfg, "rerank_ordenar_comprimento", False))
    ov_batch = int(getattr(cfg, "openvino_rerank_batch", cfg.rerank_batch))
    chave = (
        str(cfg.openvino_model_dir),
        str(cfg.cross_encoder_model),
        int(cfg.torch_threads),
        int(cfg.rerank_max_length),
        ov_batch,
        str(cfg.openvino_latency_hint),
        str(cfg.openvino_cache_dir),
        ordenar_comprimento,
    )
    with _OV_LOCK:
        if chave not in _OV_CACHE:
            _OV_CACHE[chave] = OpenVinoReranker(
                modelo_dir=cfg.openvino_model_dir,
                tokenizer_id=cfg.cross_encoder_model,
                threads=cfg.torch_threads,
                max_length=cfg.rerank_max_length,
                batch_size=ov_batch,
                latency_hint=cfg.openvino_latency_hint,
                cache_dir=cfg.openvino_cache_dir,
                ordenar_por_comprimento=ordenar_comprimento,
            )
        return _OV_CACHE[chave]
