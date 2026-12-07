"""Avalia um checkpoint NLU em um split AnotacaoNLU (Spans F1, Arestas F1, Cadeia exata, 5 classes, R1)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU
from epidemai.nlu.decodificacao_nlu import LimiaresNLU
from epidemai.nlu.inferencia_nlu import inferir_lote_preparado
from epidemai.nlu.modelo_nlu import ModeloNLU
from epidemai.nlu.tokens_nlu import preparar_entrada
from experiments.dataset_analitico.avaliacao_nlu_unificado import avaliar_pedidos


def avaliar_split(
    ckpt_path: Path,
    modelo_dir: Path,
    config_path: Path,
    split_path: Path,
    *,
    tamanho_lote: int = 32,
    datas_ref_path: Path | None = None,
    data_referencia_padrao: str | None = None,
) -> dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    enc_cfg = AutoConfig.from_pretrained(modelo_dir, local_files_only=True)
    encoder = AutoModel.from_config(enc_cfg)
    tokenizer = AutoTokenizer.from_pretrained(modelo_dir, local_files_only=True, use_fast=True)
    modelo = ModeloNLU(
        encoder,
        versao_contrato=cfg.get("versao_contrato", "2.0.0"),
        dimensao=encoder.config.hidden_size,
        cabecas_v5=bool(cfg.get("cabecas_v5", False)),
        cabecas_v6=bool(cfg.get("cabecas_v6", False)),
        usar_crf=cfg.get("usar_crf"),
    )
    modelo.load_state_dict(ckpt["modelo"], strict=True)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dispositivo.type == "cpu":
        modelo.float()
    modelo.to(dispositivo).eval()
    lim = LimiaresNLU.model_validate(ckpt["limiares"])
    temp_dec = float(ckpt.get("config", {}).get("temperatura_decisao", cfg.get("temperatura_decisao", 1.0)))
    usar_dt = bool(ckpt.get("config", {}).get("usar_data_referencia", cfg.get("usar_data_referencia", False)))

    datas_ref: dict[str, str] = {}
    if datas_ref_path is not None and datas_ref_path.is_file():
        datas_ref = dict(json.loads(datas_ref_path.read_text(encoding="utf-8")))
    elif (split_path.parent / "datas_referencia_por_id.json").is_file():
        datas_ref = dict(json.loads((split_path.parent / "datas_referencia_por_id.json").read_text(encoding="utf-8")))

    refs = []
    for ln in split_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        refs.append(AnotacaoNLU.model_validate(obj["anotacao"] if "anotacao" in obj else obj))

    if usar_dt and data_referencia_padrao is None:
        faltantes = [r.id for r in refs if r.id not in datas_ref]
        if faltantes:
            raise ValueError(
                f"{len(faltantes)} itens do split sem data_referencia; passe --datas-ref ou --data-referencia YYYY-MM-DD"
            )

    entradas = [r.entrada for r in refs]
    tokens = [
        preparar_entrada(
            e,
            tokenizer,
            limite=cfg["limite"],
            orcamento_tokens=cfg["orcamento_tokens"],
            data_referencia=(datas_ref.get(r.id) or data_referencia_padrao) if (usar_dt or data_referencia_padrao) else None,
        )
        for r, e in zip(refs, entradas, strict=True)
    ]
    with torch.inference_mode():
        resultados = inferir_lote_preparado(
            modelo,
            entradas,
            tokens,
            lim,
            decodificacao_dag=bool(cfg.get("decodificacao_dag", False)),
            decodificacao_global_dag=bool(cfg.get("decodificacao_global_dag", False)),
            absorver_spans_ponte=bool(cfg.get("absorver_spans_ponte", False)),
            fallback_por_componente=bool(cfg.get("fallback_por_componente", False)),
            tamanho_lote=tamanho_lote,
            temperatura_decisao=temp_dec,
        )
    preds = [r[0] for r in resultados]
    from epidemai.nlu.decodificacao_nlu import calcular_energia_decisoes

    lim_eng = (
        ckpt.get("politica_seletiva", {}).get("limiar_energia")
        if isinstance(ckpt.get("politica_seletiva"), dict)
        else None
    )
    if lim_eng is None:
        lim_eng = ckpt.get("energia_p95_cal")
    energias_ood: list[float] = []
    for _, saidas_it, spans_it in resultados:
        if saidas_it is not None and spans_it:
            e_val = calcular_energia_decisoes(saidas_it, spans_it, temperatura_decisao=temp_dec)
            if e_val is not None:
                energias_ood.append(e_val)
    energias_ord = sorted(energias_ood)
    resumo_energia = {
        "n": len(energias_ord),
        "p50": round(energias_ord[len(energias_ord) // 2], 4) if energias_ord else None,
        "p95": round(energias_ord[min(len(energias_ord) - 1, int(0.95 * len(energias_ord)))], 4) if energias_ord else None,
        "limiar_energia": lim_eng,
        "acima_limiar_pct": (
            round(100.0 * sum(1 for e in energias_ord if e > float(lim_eng)) / len(energias_ord), 2)
            if (energias_ord and lim_eng is not None)
            else None
        ),
    }
    metricas = avaliar_pedidos(refs, preds)

    # Recalls das 5 classes (1-comp + componentes) e R1 (executar -> documental em familia_id inedito)
    matriz_1comp: dict[str, Counter[str]] = defaultdict(Counter)
    r1_tot = 0
    r1_doc = 0
    for ref, pred in zip(refs, preds, strict=True):
        if len(ref.componentes) == 1:
            esp = ref.componentes[0].decisao
            if pred.esclarecimento is not None or not pred.componentes:
                obt = "absteve"
            elif len(pred.componentes) > 1:
                obt = "multi"
            else:
                obt = pred.componentes[0].decisao
            matriz_1comp[esp][obt] += 1
            if "inedito" in ref.familia_id:
                r1_tot += 1
                if obt == "documental":
                    r1_doc += 1

    recalls_5 = {}
    for cls in ("executar", "clarificar", "fora_escopo", "nao_respondível", "documental"):
        tot = sum(matriz_1comp[cls].values())
        recalls_5[cls] = round(100.0 * matriz_1comp[cls].get(cls, 0) / tot, 2) if tot else 0.0

    # Todos os componentes casados (IoU >= 0.5) — mede generalização além de 1-comp
    matriz_todos: dict[str, Counter[str]] = defaultdict(Counter)
    for ref, pred in zip(refs, preds, strict=True):
        if pred.esclarecimento is not None:
            continue
        for rc in ref.componentes:
            melhor_iou, melhor_pc = 0.0, None
            for pc in pred.componentes:
                inter = max(0, min(rc.trecho.fim, pc.trecho.fim) - max(rc.trecho.inicio, pc.trecho.inicio))
                uniao = max(rc.trecho.fim, pc.trecho.fim) - min(rc.trecho.inicio, pc.trecho.inicio)
                iou = inter / uniao if uniao > 0 else 0.0
                if iou > melhor_iou:
                    melhor_iou, melhor_pc = iou, pc
            if melhor_pc is not None and melhor_iou >= 0.5:
                matriz_todos[rc.decisao][melhor_pc.decisao] += 1
            else:
                matriz_todos[rc.decisao]["sem_match"] += 1

    can = metricas["canonico"]
    return {
        "n": len(refs),
        "sha256_ckpt": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "sha256_config": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "sha256_split": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "temperatura_decisao": temp_dec,
        "energia_ood": resumo_energia,
        "spans_f1_pct": round(100.0 * float(can["spans"]["f1"]), 2),
        "arestas_f1_pct": round(100.0 * float(can["arestas"]["f1"]), 2),
        "cadeia_exata_pct": round(100.0 * float(can["cadeia_exata"]["taxa"]), 2),
        "cadeia_tolerante_pct": round(100.0 * float(metricas["cadeia_tolerante"]["taxa"]), 2),
        "recalls_5_classes_pct": recalls_5,
        "recalls_todos_componentes_pct": {
            cls: round(100.0 * matriz_todos[cls].get(cls, 0) / sum(matriz_todos[cls].values()), 2)
            if sum(matriz_todos[cls].values())
            else 0.0
            for cls in ("executar", "clarificar", "fora_escopo", "nao_respondível", "documental")
        },
        "r1_inedito_para_documental": {
            "contagem": r1_doc,
            "total": r1_tot,
            "taxa_pct": round(100.0 * r1_doc / r1_tot, 2) if r1_tot else 0.0,
        },
        "matriz_1comp": {k: dict(v) for k, v in sorted(matriz_1comp.items())},
        "matriz_todos_componentes": {k: dict(v) for k, v in sorted(matriz_todos.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Avalia checkpoint NLU em split AnotacaoNLU.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--modelo-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--datas-ref", type=Path, default=None)
    parser.add_argument("--data-referencia", type=str, default=None)
    parser.add_argument("--saida", type=Path, default=None)
    args = parser.parse_args()

    res = avaliar_split(
        args.ckpt,
        args.modelo_dir,
        args.config,
        args.split,
        datas_ref_path=args.datas_ref,
        data_referencia_padrao=args.data_referencia,
    )
    if args.saida is not None:
        args.saida.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
