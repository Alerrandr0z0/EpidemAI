"""HippoRAG — Difusão associativa em grafo clínico via Personalized PageRank.

Constrói grafo de coocorrência de entidades clínicas padronizadas a partir do corpus,
e calcula boost de relevância via Personalized PageRank (PPR) em matriz esparsa CSR.
100% determinístico, auditável e sem dependência de modelos de NER/LLM.
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix, lil_matrix


from epidemai.core.texto import remover_acentos


def normalizar(s: str) -> str:
    """Remove diacríticos e normaliza para minúsculas com separador simples."""
    return remover_acentos(s).lower()


def carregar_lexico() -> dict[str, tuple[str, ...]]:
    """Léxico canônico de entidades clínicas (24 termos semente em 4 categorias)."""
    return {
        "agravo": (
            "dengue", "leptospirose", "srag", "hantavirose", "covid-19", "influenza"
        ),
        "sintoma": (
            "dispneia", "dor toracica", "cianose", "taquicardia", "tosse seca", "fadiga"
        ),
        "fator_risco": (
            "gestante", "diabetico", "obesidade", "tabagista", "imunossupressao", "idoso"
        ),
        "medicamento": (
            "oseltamivir", "nirmatrelvir", "dexametasona", "hidratacao", "oxigenoterapia", "vacinacao"
        ),
    }


def _compilar_regex_lexico(lexico: dict[str, tuple[str, ...]]) -> re.Pattern[str] | None:
    termos = {normalizar(termo) for termos in lexico.values() for termo in termos if termo}
    if not termos:
        return None
    alternacao = "|".join(re.escape(t) for t in sorted(termos, key=len, reverse=True))
    return re.compile(r"(?<!\w)(?:" + alternacao + r")(?!\w)")


def _extrair_entidades_presentes(
    texto_norm: str,
    lexico: dict[str, tuple[str, ...]],
    padrao: re.Pattern[str] | None = None,
) -> set[str]:
    compilado = padrao if padrao is not None else _compilar_regex_lexico(lexico)
    if compilado is None:
        return set()
    return set(compilado.findall(texto_norm))


def construir_grafo(
    corpus: Sequence[tuple[int, str]], lexico: dict[str, tuple[str, ...]]
) -> tuple[csr_matrix, dict[str, int], dict[int, list[int]]]:
    """Constrói matriz de adjacência linha-normalizada W e mapeamentos nó/chunk."""
    chunks_ents_raw: dict[int, set[str]] = {}
    todas_entidades: set[str] = set()
    padrao = _compilar_regex_lexico(lexico)

    for cid, texto in corpus:
        txt_norm = normalizar(texto)
        ents = _extrair_entidades_presentes(txt_norm, lexico, padrao=padrao)
        chunks_ents_raw[cid] = ents
        todas_entidades.update(ents)

    entidade_idx: dict[str, int] = {
        nome: idx for idx, nome in enumerate(sorted(todas_entidades))
    }

    chunk_ent: dict[int, list[int]] = {}
    for cid, ents in chunks_ents_raw.items():
        chunk_ent[cid] = sorted(entidade_idx[e] for e in ents if e in entidade_idx)

    n = len(entidade_idx)
    if n == 0:
        return csr_matrix((0, 0), dtype=np.float64), {}, chunk_ent

    A = lil_matrix((n, n), dtype=np.float64)
    for c_ents in chunk_ent.values():
        for i in range(len(c_ents)):
            for j in range(i + 1, len(c_ents)):
                u, v = c_ents[i], c_ents[j]
                A[u, v] += 1.0
                A[v, u] += 1.0

    # Linha-normalização W = D^-1 * A
    W = lil_matrix((n, n), dtype=np.float64)
    for i in range(n):
        grau = A.rows[i]
        if grau:
            pesos = A.data[i]
            soma = sum(pesos)
            if soma > 0:
                for col_idx, peso in zip(grau, pesos):
                    W[i, col_idx] = peso / soma
        else:
            W[i, i] = 1.0

    return W.tocsr(), entidade_idx, chunk_ent


def sementes_da_pergunta(
    pergunta: str, entidade_idx: dict[str, int], lexico: dict[str, tuple[str, ...]]
) -> dict[str, float]:
    """Identifica entidades da pergunta presentes no grafo com peso uniforme."""
    p_norm = normalizar(pergunta)
    presentes = _extrair_entidades_presentes(p_norm, lexico)
    return {e: 1.0 for e in presentes if e in entidade_idx}


def difundir_pagerank(
    sementes: dict[int, float], W: csr_matrix, d: float = 0.85, passos: int = 3
) -> np.ndarray:
    """Executa difusão iterativa Personalized PageRank."""
    n = W.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)

    q = np.zeros(n, dtype=np.float64)
    val_total = sum(sementes.values())
    if val_total > 0:
        for idx, w in sementes.items():
            if 0 <= idx < n:
                q[idx] = w / val_total
    else:
        q.fill(1.0 / n)

    p = q.copy()
    WT = W.T.tocsr()
    for _ in range(passos):
        p = (1.0 - d) * q + d * (WT @ p)
    return p


def boost_chunks(ppr: np.ndarray, chunk_ent: dict[int, list[int]]) -> dict[int, float]:
    """Calcula o boost associativo de cada chunk pela média do PPR de suas entidades."""
    boost: dict[int, float] = {}
    for cid, ents in chunk_ent.items():
        if ents and len(ppr) > 0:
            boost[cid] = float(sum(ppr[e] for e in ents) / len(ents))
        else:
            boost[cid] = 0.0
    return boost


def ranquear_chunks(ppr: np.ndarray, chunk_ent: dict[int, list[int]], *,
                    excluir: set[int], top_k: int) -> list[tuple[int, float]]:
    """Candidatos ausentes do pool, por média PPR e desempate pelo ID."""
    if top_k <= 0 or len(ppr) == 0:
        return []
    scores = boost_chunks(ppr, chunk_ent)
    candidatos = [(cid, score) for cid, score in scores.items()
                  if cid not in excluir and np.isfinite(score) and score > 0]
    return sorted(candidatos, key=lambda item: (-item[1], item[0]))[:top_k]
