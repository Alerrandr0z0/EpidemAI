"""Avaliação estratificada do pipeline RAG v2 (dev/holdout, 4 guias + OOD)."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from epidemai.core.config import Settings
from epidemai.rag.pipeline import RagPipeline
from epidemai.rag.recuperacao.retriever import RetrievalTrace


def _percentil(valores: list[float], p: float) -> float:
    if not valores:
        return 0.0
    ordenados = sorted(valores)
    idx = min(len(ordenados) - 1, max(0, int(round((p / 100.0) * (len(ordenados) - 1)))))
    return round(ordenados[idx], 2)


def main() -> None:
    cfg = Settings()
    pipe = RagPipeline(cfg)
    t_warm = time.perf_counter()
    pipe.warmup()
    warmup_ms = round((time.perf_counter() - t_warm) * 1000.0, 2)

    dados = json.loads(Path("data/avaliacao_rag_v2.json").read_text(encoding="utf-8"))
    casos = dados["casos"]

    resultados = []
    for c in casos:
        t0 = time.perf_counter()
        trace = RetrievalTrace()
        hits = pipe.recuperar(c["pergunta"], trace=trace)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        absteve = len(hits) == 0

        if c["tipo"] == "dominio":
            span = (c["trecho_esperado"] or "").lower()
            guide = (c["guide"] or "").lower()
            hit_span = any(
                span in f"{h.titulo or ''} {h.contexto or ''} {h.corpo or ''}".lower()
                for h in hits[:5]
            )
            hit_top5 = any(
                span in f"{h.titulo or ''} {h.contexto or ''} {h.corpo or ''}".lower()
                and guide in (h.guia or "").lower()
                for h in hits[:5]
            )
            acertou = (not absteve) and hit_top5
            acertou_span = (not absteve) and hit_span
        else:
            acertou = absteve
            acertou_span = absteve

        resultados.append(
            {
                "id": c["id"],
                "split": c["split"],
                "tipo": c["tipo"],
                "guide": c["guide"],
                "acertou": acertou,
                "acertou_span": acertou_span,
                "absteve": absteve,
                "motivo_abstencao": getattr(trace, "abstencao_motivo", None),
                "n_hits": len(hits),
                "lat_ms": lat_ms,
            }
        )

    def _resumir(sub: list[dict]) -> dict:
        dom = [r for r in sub if r["tipo"] == "dominio"]
        ood = [r for r in sub if r["tipo"] == "ood"]
        lats = [r["lat_ms"] for r in sub]
        return {
            "total": len(sub),
            "dominio_total": len(dom),
            "dominio_hit5": sum(1 for r in dom if r["acertou"]),
            "dominio_guia_estrito_hit5": sum(1 for r in dom if r["acertou"]),
            "dominio_span_hit5": sum(1 for r in dom if r["acertou_span"]),
            "dominio_cobertura": round(sum(1 for r in dom if r["acertou"]) / max(1, len(dom)), 4),
            "falsas_abstencoes": sum(1 for r in dom if r["absteve"]),
            "ood_total": len(ood),
            "ood_absteve": sum(1 for r in ood if r["absteve"]),
            "ood_taxa": round(sum(1 for r in ood if r["absteve"]) / max(1, len(ood)), 4),
            "lat_p50_ms": round(statistics.median(lats), 2) if lats else 0.0,
            "lat_p95_ms": _percentil(lats, 95.0),
        }

    sumario = {
        "warmup_ms": warmup_ms,
        "geral": _resumir(resultados),
        "dev": _resumir([r for r in resultados if r["split"] == "dev"]),
        "holdout": _resumir([r for r in resultados if r["split"] == "holdout"]),
        "falhas": [r for r in resultados if not r["acertou"]],
    }

    out_path = Path("data/sweep/avaliacao_rag_v2.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sumario, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in sumario.items() if k != "falhas"}, ensure_ascii=False, indent=2))
    print(f"Falhas ({len(sumario['falhas'])}):", [f["id"] for f in sumario["falhas"]])


if __name__ == "__main__":
    main()
