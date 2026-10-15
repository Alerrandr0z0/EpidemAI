"""
CROSS-ENCODERS: É A JANELA CURTA OU O IDIOMA?
===============================================
Medido no índice v5, pool de produção (denso top-20), gabarito v2:

    reranker                        janela   idioma   @1     @3     @5
    (sem rerank)                      -        -    47,4   68,4   84,2
    mmarco-mMiniLMv2-L12-H384-v1     512       PT     -    78,9   89,5
    ms-marco-MiniLM-L6-v2            512       EN    41,2      -       -   (indice v1)
    gte-reranker-modernbert-base    8192       EN       ?       ?       ?
    Qwen3-Reranker-0.6B             40960     multi      ?       ?       ?

A pergunta que este módulo responde: nos chunks com mais de 512 tokens o
reranker dá +0,0pp de ganho (medido), nos curtos dá +7,7pp. Se a causa for a
JANELA, um reranker de 8192 em inglês recupera o ganho mesmo sendo inglês. Se
for o IDIOMA, ele não recupera — e a janela era um pretexto.

São duas hipóteses com predições opostas. Rodar as duas é mais barato que
discutir qual é.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np

from avaliar import carregar_casos
from epidemai.config import Settings
from epidemai.retrieval import Retriever

CANDIDATOS = [
    # (modelo, janela declarada, idioma)
    ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", 512, "PT"),
    ("Alibaba-NLP/gte-reranker-modernbert-base", 8192, "EN"),
    ("Qwen/Qwen3-Reranker-0.6B", 40960, "multilingue"),
]


def pool_de_producao(r: Retriever, casos) -> list[list[int]]:
    return [r.buscar_denso(c.pergunta, r.cfg.top_k_denso) for c in casos]


def medir(r: Retriever, pool, casos, nome: str, k: int = 20) -> dict | None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t0 = time.perf_counter()
    try:
        tok = AutoTokenizer.from_pretrained(nome)
        dtype = torch.float32
        mdl = AutoModelForSequenceClassification.from_pretrained(nome, dtype=dtype).eval()
    except Exception as e:  # noqa: BLE001
        print(f"  {nome.split('/')[-1][:40]:42} NAO CARREGA: {type(e).__name__}: {str(e)[:40]}")
        return None
    carga = time.perf_counter() - t0

    acertos = {kk: 0 for kk in (1, 3, 5, 10, 20)}
    posicoes, t_total, n_pares, n_trunc = [], 0.0, 0, 0
    for c, ids in zip(casos, pool):
        textos = dict(r.db.execute(
            "SELECT id, texto FROM chunks WHERE id IN (%s)"
            % ",".join("?" * len(ids)), ids))
        pares = [(c.pergunta, textos.get(i, "")) for i in ids]
        b = tok([p[0] for p in pares], [p[1] for p in pares], padding=True,
                truncation=True, max_length=8192, return_tensors="pt")
        n_trunc += int((b["attention_mask"].sum(1) >= 8192).sum())
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = mdl(**b).logits.view(-1).float()
        t_total += time.perf_counter() - t0
        n_pares += len(pares)
        ordem = [ids[i] for i in logits.argsort()[::-1]]
        gab = set(c.gabarito)
        rank = next((i for i, x in enumerate(ordem, 1) if x in gab), None)
        posicoes.append(rank)
        for kk in acertos:
            if rank and rank <= kk:
                acertos[kk] += 1

    del mdl
    gc.collect()
    n = len([p for p in posicoes if p]) or 1
    return {"modelo": nome, "recall": acertos, "carga_s": round(carga, 1),
            "ms_por_par": round(1000 * t_total / max(n_pares, 1), 1),
            "truncados": n_trunc, "posicoes": posicoes}


def main(gabarito: Path, db: Path, cache: Path) -> None:
    casos = carregar_casos(gabarito)
    r = Retriever(Settings(index_db=db, cache_dir=cache), carregar_modelo=False)
    r.carregar_embeddings()
    pool = pool_de_producao(r, casos)

    base = {}
    for kk in (1, 3, 5, 10, 20):
        base[kk] = sum(1 for c, ids in zip(casos, pool)
                       if any(x in set(c.gabarito) for x in ids[:kk]))

    print("=" * 88)
    print(f"  CROSS-ENCODER: janela ou idioma?  ({len(casos)} perguntas, pool denso-20)")
    print("=" * 88)
    print(f"  {'modelo':44} {'janela':>7} {'idioma':>11} {'@1':>6} {'@3':>6} {'@5':>6} {'ms/par':>7}")

    def linha(nome, janela, idioma, rec, ms):
        print(f"  {nome.split('/')[-1][:42]:44} {janela:>7} {idioma:>11} "
              f"{rec[1]:6} {rec[3]:6} {rec[5]:6} {ms:7.1f}")

    linha("(sem rerank)", "-", "-", {kk: base[kk] for kk in base}, 0.0)
    for nome, janela, idioma in CANDIDATOS:
        res = medir(r, pool, casos, nome)
        if res:
            linha(nome, janela, idioma, res["recall"], res["ms_por_par"])


if __name__ == "__main__":
    main(Path("data/perguntas_dominio_v2.json"), Path("data/epidemai_v5.db"),
         Path("data/cache"))