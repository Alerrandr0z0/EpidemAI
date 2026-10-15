"""
RETRIEVAL HÍBRIDO — BM25 + denso (bekko) + RRF + cross-encoder
================================================================
Por que este arranjo, e não outro (tudo medido, §22 do plano):

  BM25 puro ............ 55,0% recall@5   0,3 ms
  denso (bekko) ........ 76,7% recall@5  32 ms
  cross-encoder ........ +620 ms, gain de 85%->100% de precisão (medido
                        pelo autor da técnica, NÃO por nós — ainda falta
                        medir em recall aqui, por isso rerank_enabled)

BM25 e denso erram diferente: BM25 acerta o termo técnico exato
("DT_SIN_PRI"), o denso acerta a paráfrase ("falecer" -> "óbito"). A fusão
RRF não precisa saber qual é melhor — só intercala as duas ordens.

O embedding é cacheado em disco com chave = hash do corpus. Sem isso,
indexar 2.164 chunks em CPU leva ~30 min e acontece a cada execução.
"""
from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import Settings, settings

log = logging.getLogger(__name__)

# Stopwords PT-BR足以 para não afogar o BM25 com "de/da/que/o"
STOPWORDS = {
    "de", "da", "do", "das", "dos", "para", "por", "com", "a", "o", "as", "os",
    "e", "em", "na", "no", "nos", "nas", "um", "uma", "uns", "umas", "que",
    "qual", "quais", "quando", "como", "onde", "se", "sem", "sob", "sobre",
    "ao", "aos", "à", "às", "pelo", "pela", "ou", "e", "é", "foi", "são",
}

# '?' e operador do FTS5; o except engolia o erro e devolvia lista vazia,
# fazendo o BM25 medir 0% bugado em vez do valor real.
_FTS_INVALID = re.compile(r"[^\w\s]", re.UNICODE)


def sem_acento(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn").lower()


@dataclass
class SearchHit:
    chunk_id: int
    score: float
    titulo: str
    contexto: str
    corpo: str
    guia: str
    secao: str
    # de onde veio, para a auditoria (§7.1 do plano exige rastreabilidade)
    origens: list[str] = field(default_factory=list)

    def como_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "score": round(self.score, 4),
            "titulo": self.titulo,
            "contexto": self.contexto,
            "guia": self.guia,
            "secao": self.secao,
            "origens": self.origens,
            "trecho": self.corpo[:400],
        }


class Retriever:
    """Busca híbrida sobre o índice FTS5 + embeddings."""

    def __init__(self, cfg: Settings | None = None, carregar_modelo: bool = True):
        self.cfg = cfg or settings
        if not self.cfg.index_db.exists():
            raise FileNotFoundError(
                f"índice não encontrado: {self.cfg.index_db}\n"
                "Rode: python -m epidemai.indexar"
            )
        self.db = sqlite3.connect(f"file:{self.cfg.index_db}?mode=ro", uri=True)
        self._emb_model = None
        self._ce_model = None
        self._V: np.ndarray | None = None
        self._ids: list[int] = []
        if carregar_modelo:
            self.carregar_embeddings()

    # ---------- BM25 ----------
    def _query_fts(self, pergunta: str) -> str:
        palavras = sem_acento(pergunta).split()
        termos = [_FTS_INVALID.sub("", p) for p in palavras
                  if len(p) > 2 and p not in STOPWORDS]
        termos = [t for t in termos if t]
        return " OR ".join(termos)

    def buscar_bm25(self, pergunta: str, k: int) -> list[int]:
        q = self._query_fts(pergunta)
        if not q:
            return []
        try:
            rows = self.db.execute(
                "SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY rank LIMIT ?",
                (q, k))
            return [r[0] for r in rows]
        except sqlite3.OperationalError as e:
            # nunca mais falhar em silêncio: um 0% aqui é bug, não resultado
            log.warning("FTS5 rejeitou a query %r: %s", q, e)
            return []

    # ---------- embeddings ----------
    def _chave_cache(self, nome: str) -> Path:
        docs = [r[0] for r in self.db.execute(
            "SELECT texto FROM chunks ORDER BY id")]
        h = hashlib.sha256("\x00".join(docs).encode("utf-8")).hexdigest()[:16]
        return self.cfg.cache_dir / f"emb_{nome}_{h}.npy"

    def carregar_embeddings(self, forcar: bool = False) -> None:
        from sentence_transformers import SentenceTransformer
        if self._emb_model is None:
            self._emb_model = SentenceTransformer(self.cfg.embedding_model)
        docs = [r[0] for r in self.db.execute(
            "SELECT texto FROM chunks ORDER BY id")]
        cache = self._chave_cache(self.cfg.embedding_model.split("/")[-1])
        if cache.exists() and not forcar:
            self._V = np.load(cache)
            log.info("embeddings do cache: %s %s", cache.name, self._V.shape)
        else:
            t0 = time.perf_counter()
            self._V = self._emb_model.encode(
                docs, batch_size=32, normalize_embeddings=True,
                show_progress_bar=False)
            self.cfg.garantir_dirs()
            np.save(cache, self._V)
            log.info("indexado em %.0fs -> %s", time.perf_counter() - t0, cache.name)
        self._ids = [r[0] for r in self.db.execute(
            "SELECT id FROM chunks ORDER BY id")]

    def buscar_denso(self, pergunta: str, k: int) -> list[int]:
        if self._V is None:
            self.carregar_embeddings()
        qv = self._emb_model.encode([pergunta], normalize_embeddings=True)[0]
        scores = self._V @ qv
        top = np.argsort(scores)[::-1][:k]
        return [self._ids[i] for i in top]

    # ---------- rerank ----------
    def rerank(self, pergunta: str, candidatos: list[int], k: int) -> list[int]:
        if not self.cfg.rerank_enabled or not candidatos:
            return candidatos[:k]
        from sentence_transformers import CrossEncoder
        if self._ce_model is None:
            self._ce_model = CrossEncoder(self.cfg.cross_encoder_model)
        textos = dict(self.db.execute(
            "SELECT id, texto FROM chunks WHERE id IN (%s)"
            % ",".join("?" * len(candidatos)), candidatos))
        pares = [(pergunta, textos.get(c, "")) for c in candidatos]
        scores = self._ce_model.predict(pares, batch_size=8, show_progress_bar=False)
        ordem = np.argsort(scores)[::-1]
        return [candidatos[i] for i in ordem[:k]]

    # ---------- pipeline completo ----------
    def buscar(self, pergunta: str, top_k: int | None = None) -> list[SearchHit]:
        top_k = top_k or self.cfg.top_k_final
        k1 = self.cfg.top_k_denso

        bm25 = self.buscar_bm25(pergunta, k1)
        denso = self.buscar_denso(pergunta, k1)

        # RRF: intercala as duas ordens sem precisar comparar scales
        score: dict[int, float] = {}
        origens: dict[int, list[str]] = {}
        for lista, nome in ((bm25, "bm25"), (denso, "denso")):
            for pos, cid in enumerate(lista, start=1):
                score[cid] = score.get(cid, 0.0) + 1.0 / (self.cfg.rrf_k + pos)
                origens.setdefault(cid, []).append(nome)
        if not score:
            return []

        ordenada = sorted(score, key=score.get, reverse=True)[:k1]
        rerank = self.rerank(pergunta, ordenada, top_k)

        # dict() do sqlite exige pares (id, linha). A subquery-seletor de 6
        # colunas quebrava com "length 6; 2 is required" — o SELECT direto
        # numa passagem só é o caminho limpo.
        linhas = {row[0]: row[1:] for row in self.db.execute(
            "SELECT id, titulo, contexto, corpo, guide, secao FROM chunks"
            " WHERE id IN (%s)" % ",".join("?" * len(rerank)), rerank)}
        return [SearchHit(chunk_id=cid, score=score.get(cid, 0.0),
                          titulo=linhas[cid][0] or "", contexto=linhas[cid][1] or "",
                          corpo=linhas[cid][2] or "", guia=linhas[cid][3] or "",
                          secao=linhas[cid][4] or "", origens=origens.get(cid, []))
                for cid in rerank if cid in linhas]

    def fechar(self) -> None:
        self.db.close()
