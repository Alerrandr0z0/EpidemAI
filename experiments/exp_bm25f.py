"""Experimento controlado de BM25F (Pseudo-TF e Multi-Índice) vs BM25S baseline."""

from __future__ import annotations

import json
import statistics
import time
import tracemalloc
from pathlib import Path

import numpy as np

from epidemai.core.config import Settings
from epidemai.rag.recuperacao.lexical import BM25Lexical, sem_acento
from epidemai.rag.recuperacao.retriever import RetrievalTrace, Retriever


class _BM25FMulti:
    """BM25F com 3 índices separados (capitulo, titulo, corpo) e soma ponderada normalizada."""

    def __init__(self, weights: tuple[float, float, float], k1: float = 1.5, b: float = 0.75, com_stem: bool = True) -> None:
        self.weights = weights
        self.idx_cap = BM25Lexical(k1=k1, b=b, com_stem=com_stem)
        self.idx_tit = BM25Lexical(k1=k1, b=b, com_stem=com_stem)
        self.idx_cor = BM25Lexical(k1=k1, b=b, com_stem=com_stem)
        self._ids: list[int] = []

    def indexar_campos(self, rows: list[tuple[int, str, str, str]]) -> None:
        self._ids = [r[0] for r in rows]
        self.idx_cap.indexar([(r[0], r[1]) for r in rows])
        self.idx_tit.indexar([(r[0], r[2]) for r in rows])
        self.idx_cor.indexar([(r[0], r[3]) for r in rows])

    def buscar_scores(self, pergunta: str) -> np.ndarray | None:
        w_cap, w_tit, w_cor = self.weights
        total = np.zeros(len(self._ids), dtype=np.float64)
        any_hit = False
        for idx, w in ((self.idx_cap, w_cap), (self.idx_tit, w_tit), (self.idx_cor, w_cor)):
            sc = idx.buscar_scores(pergunta)
            if sc is not None and len(sc) == len(self._ids):
                mx = float(sc.max())
                if mx > 0.0:
                    total += w * (sc.astype(np.float64) / mx)
                    any_hit = True
        return total if any_hit else None

    def buscar(self, pergunta: str, k: int) -> list[tuple[int, float]]:
        if k <= 0:
            return []
        sc = self.buscar_scores(pergunta)
        if sc is None or len(sc) == 0:
            return []
        kk = min(k, len(sc))
        idx = np.argpartition(sc, -kk)[-kk:]
        idx = idx[np.argsort(sc[idx])[::-1]]
        return [(self._ids[i], float(sc[i])) for i in idx if sc[i] > 0]


def _casa_spans_ev(caso: dict, hits: list) -> bool:
    txt = sem_acento(" ".join(f"{h.titulo} {h.contexto} {h.corpo}" for h in hits))
    spans = caso["spans"]
    if not spans:
        return True
    if isinstance(spans[0], list):
        return all(any(sem_acento(alt) in txt for alt in grp) for grp in spans)
    return any(sem_acento(s) in txt for s in spans)


def _mrr_ev(caso: dict, hits: list) -> float:
    for rank, h in enumerate(hits[:5], start=1):
        if _casa_spans_ev(caso, [h]):
            return 1.0 / rank
    return 0.0


def _avaliar_variante(nome: str, ret: Retriever, lex_obj, build_ms: float, ram_mb: float, ev_casos: list[dict], rag_casos: list[dict]) -> dict:
    ret._lex_model = lex_obj

    # 1. avaliacao_evidencia_v1
    ev_pool = ev_top1 = ev_top5 = 0
    ev_mrrs: list[float] = []
    for c in ev_casos:
        tr = RetrievalTrace()
        hits = ret.buscar(c["pergunta"], top_k=5, trace=tr)
        pool_hits = ret._montar_hits_ordenados(tr.pool_rerank[:16], {x: 1.0 for x in tr.pool_rerank[:16]}, {}, {})
        if _casa_spans_ev(c, pool_hits):
            ev_pool += 1
        if hits and _casa_spans_ev(c, hits[:1]):
            ev_top1 += 1
        if _casa_spans_ev(c, hits[:5]):
            ev_top5 += 1
        ev_mrrs.append(_mrr_ev(c, hits))

    # 2. avaliacao_rag_v2
    bm25_times: list[float] = []
    tot_times: list[float] = []
    res_rag = []
    for c in rag_casos:
        tr = RetrievalTrace()
        hits = ret.buscar(c["pergunta"], top_k=5, trace=tr)
        if "bm25" in tr.tempos_ms:
            bm25_times.append(tr.tempos_ms["bm25"])
        if "total" in tr.tempos_ms:
            tot_times.append(tr.tempos_ms["total"])
        absteve = len(hits) == 0
        if c["tipo"] == "dominio":
            sp = (c["trecho_esperado"] or "").lower()
            gd = (c["guide"] or "").lower()
            span_ok = (not absteve) and any(sp in f"{h.titulo} {h.contexto} {h.corpo}".lower() for h in hits[:5])
            estrito_ok = (not absteve) and any(
                sp in f"{h.titulo} {h.contexto} {h.corpo}".lower() and gd in (h.guia or "").lower()
                for h in hits[:5]
            )
            mrr = 0.0
            if not absteve:
                for rk, h in enumerate(hits[:5], start=1):
                    if sp in f"{h.titulo} {h.contexto} {h.corpo}".lower():
                        mrr = 1.0 / rk
                        break
            res_rag.append({"split": c["split"], "tipo": "dominio", "span": span_ok, "estrito": estrito_ok, "mrr": mrr, "abs": absteve})
        else:
            res_rag.append({"split": c["split"], "tipo": "ood", "ood_ok": absteve})

    def _sub(split: str | None) -> dict:
        sub = [r for r in res_rag if split is None or r["split"] == split]
        dom = [r for r in sub if r["tipo"] == "dominio"]
        ood = [r for r in sub if r["tipo"] == "ood"]
        return {
            "span@5": f"{sum(r['span'] for r in dom)}/{len(dom)}",
            "guia_estrito@5": f"{sum(r['estrito'] for r in dom)}/{len(dom)}",
            "mrr@5": round(statistics.mean(r["mrr"] for r in dom), 4),
            "falsas_abstencoes": sum(r["abs"] for r in dom),
            "ood": f"{sum(r['ood_ok'] for r in ood)}/{len(ood)}",
        }

    return {
        "nome": nome,
        "build_ms": round(build_ms, 1),
        "ram_mb": round(ram_mb, 2),
        "bm25_p50_ms": round(statistics.median(bm25_times), 3) if bm25_times else 0.0,
        "total_p50_ms": round(statistics.median(tot_times), 2) if tot_times else 0.0,
        "ev_v1": {
            "pool@16": ev_pool,
            "@1": ev_top1,
            "@5": ev_top5,
            "mrr@5": round(statistics.mean(ev_mrrs), 4),
        },
        "rag_v2_geral": _sub(None),
        "rag_v2_dev": _sub("dev"),
        "rag_v2_holdout": _sub("holdout"),
    }


def main() -> None:
    cfg = Settings()
    ret = Retriever(cfg)
    ret.warmup_embeddings()
    ret.warmup_reranker()

    rows = list(ret.db.execute("SELECT id, COALESCE(capitulo,''), COALESCE(titulo,''), COALESCE(texto,''), COALESCE(corpo,'') FROM chunks ORDER BY id"))
    ev_casos = json.loads(Path("data/avaliacao_evidencia_v1.json").read_text(encoding="utf-8"))["casos"]
    rag_casos = json.loads(Path("data/avaliacao_rag_v2.json").read_text(encoding="utf-8"))["casos"]

    resultados = []

    # 1. Baseline BM25S
    tracemalloc.start()
    t0 = time.perf_counter()
    base_lex = BM25Lexical(k1=cfg.bm25_k1, b=cfg.bm25_b, com_stem=cfg.bm25_stem)
    base_lex.indexar([(r[0], r[3]) for r in rows])
    b_ms = (time.perf_counter() - t0) * 1000
    cur_m, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    resultados.append(_avaliar_variante("baseline_bm25s", ret, base_lex, b_ms, cur_m / 1e6, ev_casos, rag_casos))

    # 2. Pseudo-TF BM25F
    for w_cap, w_tit in ((2, 2), (3, 2), (3, 3), (4, 2)):
        tracemalloc.start()
        t0 = time.perf_counter()
        lex = BM25Lexical(k1=cfg.bm25_k1, b=cfg.bm25_b, com_stem=cfg.bm25_stem)
        docs = [
            (r[0], " ".join(([r[1]] * w_cap) + ([r[2]] * w_tit) + [r[3]]))
            for r in rows
        ]
        lex.indexar(docs)
        b_ms = (time.perf_counter() - t0) * 1000
        cur_m, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        resultados.append(_avaliar_variante(f"pseudo_tf_c{w_cap}_t{w_tit}", ret, lex, b_ms, cur_m / 1e6, ev_casos, rag_casos))

    # 3. Multi-Índice BM25F
    for weights in ((0.35, 0.25, 0.40), (0.25, 0.25, 0.50)):
        tracemalloc.start()
        t0 = time.perf_counter()
        lex_m = _BM25FMulti(weights=weights, k1=cfg.bm25_k1, b=cfg.bm25_b, com_stem=cfg.bm25_stem)
        lex_m.indexar_campos([(r[0], r[1], r[2], r[4]) for r in rows])
        b_ms = (time.perf_counter() - t0) * 1000
        cur_m, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        resultados.append(_avaliar_variante(f"multi_{weights[0]}_{weights[1]}_{weights[2]}", ret, lex_m, b_ms, cur_m / 1e6, ev_casos, rag_casos))

    out = Path("data/sweep/exp_bm25f.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in resultados:
        print(
            f"{r['nome']:20s} | ev(@1={r['ev_v1']['@1']},@5={r['ev_v1']['@5']},mrr={r['ev_v1']['mrr@5']}) "
            f"| dev(est={r['rag_v2_dev']['guia_estrito@5']},mrr={r['rag_v2_dev']['mrr@5']}) "
            f"| hold(est={r['rag_v2_holdout']['guia_estrito@5']},mrr={r['rag_v2_holdout']['mrr@5']}) "
            f"| bm25={r['bm25_p50_ms']}ms ram={r['ram_mb']}MB"
        )


if __name__ == "__main__":
    main()
