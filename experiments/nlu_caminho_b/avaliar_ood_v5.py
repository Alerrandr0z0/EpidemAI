"""Avaliação OOD em `benchmark_ood_v5.jsonl` com AUROC, TPR@95%ID (Mahalanobis/energia/k-NN) e matriz seletiva."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from epidemai.nlu.contrato_nlu_unificado import EntradaNLU
from experiments.nlu_caminho_b.avaliar_nlu_split import (
    aplicar_seletividade_lote,
    carregar_modelo_nlu_checkpoint,
    inferir_lote_nlu,
)


def _auroc_e_tpr95(escores_id: list[float], escores_ood: list[float]) -> tuple[float | None, float | None]:
    """Calcula AUROC e TPR quando 95% do conjunto ID é aceito (escore maior = mais OOD)."""
    if not escores_id or not escores_ood:
        return None, None
    from sklearn.metrics import roc_auc_score

    y_true = [0] * len(escores_id) + [1] * len(escores_ood)
    y_score = [*escores_id, *escores_ood]
    auroc = float(roc_auc_score(y_true, y_score))
    id_ord = sorted(escores_id)
    idx_95 = min(len(id_ord) - 1, int(0.95 * len(id_ord)))
    limiar_95 = id_ord[idx_95]
    tpr_95 = sum(1 for v in escores_ood if v > limiar_95) / len(escores_ood)
    return round(auroc, 4), round(100.0 * tpr_95, 2)


def avaliar_ood_v5(
    ckpt_path: Path,
    modelo_dir: Path,
    config_path: Path,
    ood_path: Path,
    *,
    data_referencia: str = "2026-06-15",
    tamanho_lote: int = 32,
) -> dict[str, Any]:
    bundle = carregar_modelo_nlu_checkpoint(ckpt_path, modelo_dir, config_path)
    casos = [json.loads(ln) for ln in ood_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    entradas = [EntradaNLU(pergunta=c["pergunta"], historico=[]) for c in casos]
    dts = [data_referencia] * len(entradas)

    resultados = inferir_lote_nlu(bundle, entradas, datas_referencia=dts, tamanho_lote=tamanho_lote)
    _, metas_sel, resumo_sel = aplicar_seletividade_lote(resultados, bundle)

    por_estrato: dict[str, Counter[str]] = defaultdict(Counter)
    seletivo_por_estrato: dict[str, Counter[str]] = defaultdict(Counter)
    mah_id, mah_anom = [], []
    eng_id, eng_anom = [], []

    for caso, (pred, _, _), meta in zip(casos, resultados, metas_sel, strict=True):
        estrato = caso["estrato_ood"]
        if pred.esclarecimento is not None or not pred.componentes:
            obt = "absteve"
        elif len(pred.componentes) > 1:
            obt = "multi"
        else:
            obt = pred.componentes[0].decisao
        por_estrato[estrato][obt] += 1
        seletivo_por_estrato[estrato][meta["motivo_roteamento"]] += 1

        d_mah = meta.get("distancia_mahalanobis")
        d_eng = meta.get("energia_max")
        if estrato == "in_domain":
            if d_mah is not None:
                mah_id.append(float(d_mah))
            if d_eng is not None:
                eng_id.append(float(d_eng))
        elif estrato == "anomalia_entrada":
            if d_mah is not None:
                mah_anom.append(float(d_mah))
            if d_eng is not None:
                eng_anom.append(float(d_eng))

    auroc_mah, tpr95_mah = _auroc_e_tpr95(mah_id, mah_anom)
    auroc_eng, tpr95_eng = _auroc_e_tpr95(eng_id, eng_anom)

    n_anom = sum(seletivo_por_estrato["anomalia_entrada"].values())
    rej_anom = n_anom - seletivo_por_estrato["anomalia_entrada"].get("aceito", 0)
    n_id = sum(seletivo_por_estrato["in_domain"].values())
    aceitos_id = seletivo_por_estrato["in_domain"].get("aceito", 0)

    return {
        "n": len(casos),
        "sha256_ckpt": bundle["sha256_ckpt"],
        "por_estrato": {k: dict(v) for k, v in sorted(por_estrato.items())},
        "seletivo_por_estrato": {k: dict(v) for k, v in sorted(seletivo_por_estrato.items())},
        "rejeicao_anomalia_pct": round(100.0 * rej_anom / n_anom, 2) if n_anom else 0.0,
        "aceitacao_in_domain_pct": round(100.0 * aceitos_id / n_id, 2) if n_id else 0.0,
        "mahalanobis_auroc": auroc_mah,
        "mahalanobis_tpr95_pct": tpr95_mah,
        "energia_auroc": auroc_eng,
        "energia_tpr95_pct": tpr95_eng,
        "mahalanobis_ood": resumo_sel["mahalanobis_ood"],
        "energia_ood": resumo_sel["energia_ood"],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--modelo-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--ood", type=Path, default=Path(__file__).resolve().parent / "benchmark_ood_v5.jsonl")
    p.add_argument("--data-referencia", type=str, default="2026-06-15")
    p.add_argument("--tamanho-lote", type=int, default=32)
    p.add_argument("--saida", type=Path, default=None)
    args = p.parse_args(argv)
    res = avaliar_ood_v5(
        args.ckpt,
        args.modelo_dir,
        args.config,
        args.ood,
        data_referencia=args.data_referencia,
        tamanho_lote=args.tamanho_lote,
    )
    if args.saida is not None:
        args.saida.parent.mkdir(parents=True, exist_ok=True)
        args.saida.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
