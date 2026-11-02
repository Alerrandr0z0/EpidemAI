"""Late Interaction (ColBERT) opcional para reranking em CPU.

O import do FastEmbed é deliberadamente preguiçoso: a suíte unitária roda
sem baixar/carregar modelos e o motor legado continua sendo o padrão.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def pontuar_maxsim(emb_q: np.ndarray, emb_d: np.ndarray) -> float:
    """Soma, por token da query, o maior cosseno contra tokens do documento."""
    q = np.asarray(emb_q, dtype=np.float32)
    d = np.asarray(emb_d, dtype=np.float32)
    if q.ndim != 2 or d.ndim != 2 or q.shape[1] != d.shape[1]:
        raise ValueError("embeddings devem ser matrizes 2D com a mesma dimensão")
    if q.shape[0] == 0 or d.shape[0] == 0:
        return 0.0
    qn = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    dn = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    return float(np.max(qn @ dn.T, axis=1).sum())


class ColBertReranker:
    """Wrapper mínimo do FastEmbed para pontuar pares por MaxSim."""

    def __init__(self, modelo: str = "answerdotai/answerai-colbert-small-v1",
                 cache_dir: Path | str | None = None, threads: int = 4,
                 batch_size: int = 8) -> None:
        self.modelo = modelo
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.threads = threads
        self.batch_size = batch_size
        self._engine = None

    def status(self) -> dict[str, object]:
        return {"engine": "colbert", "model": self.modelo, "experimental": True,
                "backend": "CPUExecutionProvider", "precision": "unknown",
                "loaded": self._engine is not None, "batch_size": self.batch_size}

    def carregar(self) -> None:
        if self._engine is not None:
            return
        from fastembed import LateInteractionTextEmbedding
        self._engine = LateInteractionTextEmbedding(
            model_name=self.modelo,
            cache_dir=self.cache_dir,
            threads=self.threads,
            providers=["CPUExecutionProvider"],
        )

    def pontuar(self, pergunta: str, documentos: list[str]) -> np.ndarray:
        if not documentos:
            return np.empty(0, dtype=np.float32)
        self.carregar()
        query = next(iter(self._engine.query_embed(pergunta)))
        passages = self._engine.passage_embed(documentos, batch_size=self.batch_size)
        return np.asarray([pontuar_maxsim(query, doc) for doc in passages],
                          dtype=np.float32)
