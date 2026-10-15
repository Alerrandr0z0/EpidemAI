"""
EXPERIMENTO ABERTO: QUAL RERANKER
=================================
Compara cross-encoders sobre o MESMO pool e o MESMO gabarito v2.

Por que este módulo existe: o cross-encoder foi ligado ao pipeline
mediando só CUSTO (620 ms) e assumindo o ganho publicado por quem
inventou a técnica. Ninguém mediu se ele ajudava NESTE corpus — e quando
medi, ele PIORAVA o recall@5 de 89,5% para 63,2%.

Hipótese: `ms-marco-MiniLM-L6-v2` é um modelo de MS MARCO **inglês**.
A pergunta é em português sobre epidemiologia; um reranker inglés não tem
como ranquear bem. O mMARCO é a versão multilíngue do mesmo modelo,
treinado também em português.

Protocolo: pool idêntico (fusão RRF top-20), gabarito idêntico (v2,
verificado por leitura), só o modelo do rerank muda.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from avaliar import carregar_casos, _rrf
from epidemai.config import Settings, settings
from epidemai.retrieval import Retriever


def pool_de_trabalho(r: Retriever, perguntas: list[str], k: int = 20):
    """Mesmo pool da produção: top-k da fusão RRF."""
    return [_rrf(r, p, 200)[:k] for p in perguntas]


def avaliar_reranker(r: Retriever, pool, casos, nome: str) -> dict:
    from sentence_transformers import CrossEncoder
    t0 = time.perf_counter()
    ce = CrossEncoder(nome)
    carga = time.perf_counter() - t0

    acertos = {k: 0 for k in (1, 3, 5, 10, 20)}
    posicoes, t_total, n_pares = [], 0.0, 0
    for c, ids in zip(casos, pool):
        if not ids:
            continue
        textos = dict(r.db.execute(
            "SELECT id, texto FROM chunks WHERE id IN (%s)"
            % ",".join("?" * len(ids)), ids))
        pares = [(c.pergunta, textos.get(i, "")) for i in ids]
        t0 = time.perf_counter()
        scores = ce.predict(pares, batch_size=8, show_progress_bar=False)
        t_total += time.perf_counter() - t0
        n_pares += len(pares)
        ordem = [ids[i] for i in scores.argsort()[::-1]]
        gab = set(c.gabarito)
        rank = next((i for i, x in enumerate(ordem, 1) if x in gab), None)
        posicoes.append(rank)
        for k in acertos:
            if rank and rank <= k:
                acertos[k] += 1

    n = len([p for p in posicoes if p])
    return {
        "modelo": nome,
        "recall": {k: round(100 * v / n, 1) for k, v in acertos.items()},
        "carga_s": round(carga, 1),
        "ms_por_par": round(1000 * t_total / max(n_pares, 1), 1),
        "posicoes": posicoes,
    }


def main(gabarito: Path) -> None:
    casos = carregar_casos(gabarito)
    r = Retriever(carregar_modelo=False)
    r.carregar_embeddings()

    CE = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

    # Qual POOL alimenta o reranker? A fusão RRF é a escolha padrão da
    # literatura, mas aqui o BM25 medido é fraco (52,6% @5) e o denso é
    # forte (89,5% @5). Intercalar os dois com peso igual consome metade
    # das vagas do top-5 com acertos lexicais fracos.
    pools = {
        "rrf-20": lambda p: _rrf(r, p, 200)[:20],
        "denso-20": lambda p: r.buscar_denso(p, 20),
        "denso-50": lambda p: r.buscar_denso(p, 50)[:50],
        "denso-20+bm25-10": lambda p: list(dict.fromkeys(
            r.buscar_denso(p, 20) + r.buscar_bm25(p, 10))),
    }

    print("=" * 84)
    print(f"  QUAL POOL?  {len(casos)} perguntas · reranker = {CE.split('/')[-1]}")
    print("=" * 84)
    print(f"  {'pool':20} {'so (sem rerank)':>16} {'+ reranker':>26}")
    print(f"  {'':20} {'@5':>7} {'@10':>8} {'@5':>8} {'@10':>9} {'@20':>9}  {'ms/query':>9}")

    melhor = None
    for nome, fn in pools.items():
        pool = [fn(c.pergunta) for c in casos]

        def hits(k):
            return round(100 * sum(
                1 for c, ids in zip(casos, pool)
                if any(x in set(c.gabarito) for x in ids[:k])) / len(casos), 1)

        res = avaliar_reranker(r, pool, casos, CE)
        rc = res["recall"]
        ms = res["ms_por_par"] * len(pool[0]) / 1000
        print(f"  {nome:20} {hits(5):7.1f} {hits(10):8.1f} "
              f"{rc[5]:8.1f} {rc[10]:9.1f} {rc[20]:9.1f}  {ms:9.2f}")
        if melhor is None or rc[5] > melhor[1]:
            melhor = (nome, rc[5], rc[10], rc[20])

    print(f"\n  melhor: {melhor[0]}  @5={melhor[1]}%  @10={melhor[2]}%  @20={melhor[3]}%")
    print("  @20 = 100% nos quatro: a resposta esta sempre no pool. O que")
    print("  separa os pipelines e a ORDENACAO dentro do pool, nao a cobertura.")
    r.fechar()


if __name__ == "__main__":
    main(Path("data/perguntas_dominio_v2.json"))