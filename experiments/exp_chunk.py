"""
QUAL O TAMANHO IDEAL DE CHUNK?
==============================
Pergunta que não se responde por intuição. Há duas forças opostas:

  CHUNK PEQUENO  -> cabe na janela do reranker (512 tokens), que hoje dá
                    +7,7pp de ganho nos curtos e +0,0pp nos longos. Mas
                    fragmenta: uma definição partida em dois pode não estar
                    inteira em nenhum dos dois, e os pedaços inúteis passam a
                    disputar as vagas do top-5.
  CHUNK GRANDE   -> mais contexto para o LLM e menos fragmentação. Mas
                    trunca no reranker e enters ruido no embedding.

Protocolo: para cada tamanho, reindexa, re-embute, REMAPEA o gabarito (o
chunk_id muda quando a segmentação muda) e mede o pipeline de produção
(denso-20 -> mmarco -> top-5). Mesma pergunta, mesmo gabarito, só o tamanho
muda.

O remapeamento é obrigatório: medir contra ids velhos daria recall sem
sentido, porque "o chunk certo" passou a ter outro número.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from avaliar import carregar_casos
from epidemai.config import Settings
from remapear import remapear
from epidemai.retrieval import Retriever

TAMANHOS = [150, 250, 350, 450, 600]   # palavras por chunk
RAIZ = Path(__file__).resolve().parents[2]


def indexar_com(tamanho: int, workdir: Path) -> Path:
    """Reindexa num diretório isolado, sem tocar no índice de produção."""
    workdir.mkdir(parents=True, exist_ok=True)
    db = workdir / f"idx_{tamanho}.db"
    cache = workdir / "cache"
    cache.mkdir(exist_ok=True)

    # mexe só nesta invocação: o indexador lê do módulo
    import epidemai.indexar as ix
    original = ix.MAX_PAL_CHUNK
    ix.MAX_PAL_CHUNK = tamanho
    # teto de caracteres proporcional, senão o cap de 4000 vira o gargalo e
    # o teste mede sempre o mesmo tamanho efetivo
    ix.MAX_CHARS_CHUNK = max(2000, tamanho * 9)
    try:
        ok = ix.indexar(RAIZ / "docs", db, forcar_emb=False)
    finally:
        ix.MAX_PAL_CHUNK = original
    if not ok:
        raise RuntimeError(f"gate reprovou com MAX_PAL_CHUNK={tamanho}")
    return db


def medir(db: Path, cache: Path, gabarito: Path) -> dict:
    casos = carregar_casos(gabarito)
    r = Retriever(Settings(index_db=db, cache_dir=cache), carregar_modelo=False)
    r.carregar_embeddings()
    textos = dict(r.db.execute("SELECT id, texto FROM chunks"))

    acertos = {k: 0 for k in (1, 3, 5, 10)}
    trunc = 0
    t0 = time.perf_counter()
    for c in casos:
        hits = r.buscar(c.pergunta, top_k=10)
        ordem = [h.chunk_id for h in hits]
        gab = set(c.gabarito)
        trunc += sum(1 for x in ordem if len(textos[x]) > 2000)  # ~512 tokens
        rank = next((i for i, x in enumerate(ordem, 1) if x in gab), None)
        for k in acertos:
            if rank and rank <= k:
                acertos[k] += 1
    dt = time.perf_counter() - t0

    tot = r.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    n_ch = len(textos)
    r.fechar()
    n = len(casos)
    return {
        "chunks": n_ch,
        "recall": {k: round(100 * v / n, 1) for k, v in acertos.items()},
        "trunc_pct": round(100 * trunc / max(n * 10, 1), 1),
        "ms_por_query": round(1000 * dt / n),
        "total": n_ch,
    }


def main() -> None:
    work = RAIZ / "data" / "sweep"
    base = RAIZ / "data" / "perguntas_v2_gabarito.json"   # gabarito em ids do idx 450
    producao = RAIZ / "data" / "epidemai.db"
    if not base.exists():
        base = RAIZ / "data" / "perguntas_dominio_v2.json"

    print("=" * 86)
    print("  TAMANHO DE CHUNK — sweep (palavras por chunk)")
    print("=" * 86)
    print(f"  {'palavras':>9} {'chunks':>7} {'@1':>6} {'@3':>6} {'@5':>6} "
          f"{'@10':>6} {'trunc%':>7} {'ms/query':>9}")
    resultados = []
    for tam in TAMANHOS:
        t0 = time.perf_counter()
        try:
            db = indexar_com(tam, work)
            # remapeia o gabarito para os ids deste índice
            gab = work / f"gab_{tam}.json"
            remapear(producao, db, base, gab)
            r = medir(db, work / "cache", gab)
        except Exception as e:  # noqa: BLE001
            print(f"  {tam:9} FALHOU: {type(e).__name__}: {str(e)[:50]}")
            continue
        rc = r["recall"]
        print(f"  {tam:9} {r['chunks']:7} {rc[1]:6.1f} {rc[3]:6.1f} {rc[5]:6.1f} "
              f"{rc[10]:6.1f} {r['trunc_pct']:7.1f} {r['ms_por_query']:9.0f}"
              f"   [{time.perf_counter()-t0:.0f}s]")
        resultados.append((tam, r))

    if resultados:
        melhor = max(resultados, key=lambda kv: (kv[1]["recall"][1], kv[1]["recall"][5]))
        print(f"\n  melhor por @1: {melhor[0]} palavras "
              f"(@1={melhor[1]['recall'][1]}%, @5={melhor[1]['recall'][5]}%)")
        (work / "sweep.json").write_text(json.dumps(
            [{"palavras": t, **r} for t, r in resultados], ensure_ascii=False, indent=1),
            encoding="utf-8")


if __name__ == "__main__":
    main()