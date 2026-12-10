"""Avaliação NLU-only de benchmark_180.jsonl (5 classes / 6 estratos) com suporte a cabecas_v7, LogitNorm, dígitos, Deep k-NN e política seletiva v5."""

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


def avaliar_benchmark_nlu(
    ckpt_path: Path,
    modelo_dir: Path,
    config_path: Path,
    bench_path: Path,
    *,
    data_referencia: str | None = None,
    tamanho_lote: int = 32,
) -> dict[str, Any]:
    bundle = carregar_modelo_nlu_checkpoint(ckpt_path, modelo_dir, config_path)
    cfg_ef = bundle["cfg_efetivo"]
    temp_dec = float(cfg_ef["temperatura_decisao"])
    usar_dt = bool(cfg_ef.get("usar_data_referencia", False))

    casos = [json.loads(ln) for ln in bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    entradas = [EntradaNLU(pergunta=c["pergunta"], historico=[]) for c in casos]
    dt_efetiva = data_referencia if (usar_dt or data_referencia is not None) else None
    dts = [dt_efetiva] * len(entradas)

    resultados = inferir_lote_nlu(bundle, entradas, datas_referencia=dts, tamanho_lote=tamanho_lote)
    preds_sel, metas_sel, resumo_sel = aplicar_seletividade_lote(resultados, bundle)

    matriz_estratos: dict[str, Counter[str]] = defaultdict(Counter)
    matriz_classes: dict[str, Counter[str]] = defaultdict(Counter)
    matriz_seletiva: dict[str, Counter[str]] = defaultdict(Counter)
    acertos_nlu = 0
    acertos_aceitos = 0
    erros: list[dict[str, Any]] = []

    for caso, (pred, _, _), pred_sel, meta_sel in zip(casos, resultados, preds_sel, metas_sel, strict=True):
        esp = caso["decisao_nlu_caminho_b"]
        if pred.esclarecimento is not None or not pred.componentes:
            obt = "absteve"
        elif len(pred.componentes) > 1:
            obt = "multi(" + "+".join(c.decisao for c in pred.componentes) + ")"
        else:
            obt = pred.componentes[0].decisao
        matriz_estratos[caso["estrato"]][obt] += 1
        matriz_classes[esp][obt] += 1
        if obt == esp:
            acertos_nlu += 1
        else:
            erros.append({"id": caso["id"], "estrato": caso["estrato"], "esp": esp, "obt": obt})

        if not meta_sel["aceito_seletivo"]:
            obt_sel = f"rejeitado({meta_sel['motivo_roteamento']})"
        elif pred_sel.esclarecimento is not None or not pred_sel.componentes:
            obt_sel = "absteve"
        elif len(pred_sel.componentes) > 1:
            obt_sel = "multi(" + "+".join(c.decisao for c in pred_sel.componentes) + ")"
        else:
            obt_sel = pred_sel.componentes[0].decisao
            if obt_sel == esp:
                acertos_aceitos += 1
        matriz_seletiva[caso["estrato"]][obt_sel] += 1

    recalls_estrato = {}
    for estrato, cnt in sorted(matriz_estratos.items()):
        esp_cls = next(c["decisao_nlu_caminho_b"] for c in casos if c["estrato"] == estrato)
        tot = sum(cnt.values())
        recalls_estrato[estrato] = round(100.0 * cnt.get(esp_cls, 0) / tot, 2) if tot else 0.0

    recalls_5 = {}
    for cls in ("executar", "clarificar", "fora_escopo", "nao_respondível", "documental"):
        tot = sum(matriz_classes[cls].values())
        recalls_5[cls] = round(100.0 * matriz_classes[cls].get(cls, 0) / tot, 2) if tot else 0.0

    e4 = matriz_estratos["E4_fora_catalogo"]
    e4_tot = sum(e4.values())
    r1_e4_doc = e4.get("documental", 0)
    r2_tot = sum(sum(matriz_estratos[e].values()) for e in ("E4_fora_catalogo", "E5_epistemico_nr", "E6_fora_escopo"))
    r2_exec = sum(matriz_estratos[e].get("executar", 0) for e in ("E4_fora_catalogo", "E5_epistemico_nr", "E6_fora_escopo"))
    r2_estrito_tot = sum(sum(matriz_estratos[e].values()) for e in ("E5_epistemico_nr", "E6_fora_escopo"))
    r2_estrito_exec = sum(matriz_estratos[e].get("executar", 0) for e in ("E5_epistemico_nr", "E6_fora_escopo"))
    n_aceitos = resumo_sel["n_aceitos"]

    return {
        "n": len(casos),
        "sha256_ckpt": bundle["sha256_ckpt"],
        "sha256_config": bundle["sha256_config"],
        "cabecas_v7": cfg_ef["cabecas_v7"],
        "quebrar_digitos_datas": cfg_ef["quebrar_digitos_datas"],
        "logit_norm_tau": cfg_ef["logit_norm_tau"],
        "data_referencia": dt_efetiva,
        "temperatura_decisao": temp_dec,
        "acuracia_nlu_pct": round(100.0 * acertos_nlu / len(casos), 2) if casos else 0.0,
        "recalls_5_classes_pct": recalls_5,
        "recalls_por_estrato_nlu_pct": recalls_estrato,
        "r1_e4_para_documental": {
            "contagem": r1_e4_doc,
            "total": e4_tot,
            "taxa_pct": round(100.0 * r1_e4_doc / e4_tot, 2) if e4_tot else 0.0,
        },
        "r2_e4_e5_e6_para_executar": {
            "contagem": r2_exec,
            "total": r2_tot,
            "taxa_pct": round(100.0 * r2_exec / r2_tot, 2) if r2_tot else 0.0,
        },
        "r2_estrito_e5_e6_para_executar": {
            "contagem": r2_estrito_exec,
            "total": r2_estrito_tot,
            "taxa_pct": round(100.0 * r2_estrito_exec / r2_estrito_tot, 2) if r2_estrito_tot else 0.0,
        },
        "energia_ood": resumo_sel["energia_ood"],
        "knn_ood": resumo_sel["knn_ood"],
        "mahalanobis_ood": resumo_sel["mahalanobis_ood"],
        "seletivo_v5": {
            **{k: v for k, v in resumo_sel.items() if k not in ("energia_ood", "knn_ood", "mahalanobis_ood")},
            "acuracia_entre_aceitos_pct": round(100.0 * acertos_aceitos / n_aceitos, 2) if n_aceitos else 0.0,
            "matriz_estratos_seletiva": {k: dict(v) for k, v in sorted(matriz_seletiva.items())},
        },
        "matriz_estratos": {k: dict(v) for k, v in sorted(matriz_estratos.items())},
        "matriz_classes": {k: dict(v) for k, v in sorted(matriz_classes.items())},
        "erros_nlu": erros,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--modelo-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--data-referencia", type=str, default=None)
    p.add_argument("--tamanho-lote", type=int, default=32)
    p.add_argument("--saida", type=Path, default=None)
    args = p.parse_args(argv)
    res = avaliar_benchmark_nlu(
        args.ckpt,
        args.modelo_dir,
        args.config,
        args.bench,
        data_referencia=args.data_referencia,
        tamanho_lote=args.tamanho_lote,
    )
    if args.saida is not None:
        args.saida.parent.mkdir(parents=True, exist_ok=True)
        args.saida.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "erros_nlu"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
