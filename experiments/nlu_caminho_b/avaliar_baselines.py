"""Avaliação de baselines da Etapa 0 (sistema atual sem NLU e B-Ingênuo com NorBERTo em CPU)."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from epidemai.consultas.orquestrador import _documental_direto
from .auditar_disjuncao import BENCHMARK_JSONL, carregar_casos
from .schema import CasoBenchmark

RAIZ = Path(__file__).resolve().parents[2]
SAIDA_PADRAO = Path(__file__).resolve().parent / "baseline_etapa0.json"
PROVA_REAL = RAIZ / "docs/superpowers/reports/desacoplamento-planejador-real.json"


def classificar_predicao_nlu(anotacao: Any) -> str:
    """Resume a predição NLU de um pedido para a matriz estrato × decisão."""
    if getattr(anotacao, "esclarecimento", None) is not None or not getattr(anotacao, "componentes", None):
        return "absteve"
    comps = anotacao.componentes
    if len(comps) > 1:
        decs = {c.decisao for c in comps}
        if len(decs) == 1:
            return f"multi:{next(iter(decs))}"
        return "multi_misto"
    return str(comps[0].decisao)


def agregar_resultados_nlu(
    casos: list[CasoBenchmark],
    preditor: Callable[[str], Any],
    *,
    warmup: int = 3,
) -> dict[str, Any]:
    """Executa um preditor sobre os 180 casos e agrega matrizes e latência."""
    for c in casos[:warmup]:
        preditor(c.pergunta)

    matriz: dict[str, Counter[str]] = defaultdict(Counter)
    e4_subtipos: dict[str, Counter[str]] = defaultdict(Counter)
    latencias_ms: list[float] = []

    for c in casos:
        t0 = time.perf_counter()
        anot = preditor(c.pergunta)
        latencias_ms.append((time.perf_counter() - t0) * 1000.0)
        classe = classificar_predicao_nlu(anot)
        matriz[c.estrato][classe] += 1
        if c.estrato == "E4_fora_catalogo" and c.subtipo_e4:
            e4_subtipos[c.subtipo_e4][classe] += 1

    lats_ord = sorted(latencias_ms)
    p50 = statistics.median(lats_ord) if lats_ord else 0.0
    p95 = lats_ord[min(len(lats_ord) - 1, int(0.95 * len(lats_ord)))] if lats_ord else 0.0

    e4_tot = sum(matriz["E4_fora_catalogo"].values())
    e4_doc = matriz["E4_fora_catalogo"].get("documental", 0)
    e4_clar = matriz["E4_fora_catalogo"].get("clarificar", 0)
    e4_exec = matriz["E4_fora_catalogo"].get("executar", 0)
    e4_nr = matriz["E4_fora_catalogo"].get("nao_respondível", 0)

    return {
        "n": len(casos),
        "matriz_estrato_decisao": {k: dict(v) for k, v in sorted(matriz.items())},
        "e4_por_subtipo": {k: dict(v) for k, v in sorted(e4_subtipos.items())},
        "residuo_r1_e4_para_documental": {
            "contagem": e4_doc,
            "total": e4_tot,
            "taxa": round(e4_doc / e4_tot, 4) if e4_tot else 0.0,
        },
        "e4_para_clarificar": {"contagem": e4_clar, "taxa": round(e4_clar / e4_tot, 4) if e4_tot else 0.0},
        "e4_para_executar": {"contagem": e4_exec, "taxa": round(e4_exec / e4_tot, 4) if e4_tot else 0.0},
        "e4_para_nao_respondivel": {"contagem": e4_nr, "taxa": round(e4_nr / e4_tot, 4) if e4_tot else 0.0},
        "latencia_cpu_ms": {
            "media": round(statistics.mean(latencias_ms), 2) if latencias_ms else 0.0,
            "p50": round(p50, 2),
            "p95": round(p95, 2),
        },
    }


def _resumo_baseline_atual(casos: list[CasoBenchmark]) -> dict[str, Any]:
    e1 = [c for c in casos if c.estrato == "E1_documental"]
    e1_direto = sum(1 for c in e1 if _documental_direto(c.pergunta))
    prova_real = {}
    if PROVA_REAL.is_file():
        itens = json.loads(PROVA_REAL.read_text(encoding="utf-8"))
        mutilados = sum(
            1
            for it in itens
            if it.get("esperado") == "clarificar" and it.get("resultado", {}).get("acao") == "consultar"
        )
        lats = [float(it["latencia_s"]) for it in itens if "latencia_s" in it]
        prova_real = {
            "total": len(itens),
            "propostas_mutiladas_indevidas": mutilados,
            "latencia_media_s": round(statistics.mean(lats), 2) if lats else None,
        }
    return {
        "e1_coberto_por_documental_direto": f"{e1_direto}/{len(e1)}",
        "e1_enviado_ao_gemma_planejador": f"{len(e1) - e1_direto}/{len(e1)}",
        "suporte_nativo_nao_respondivel": False,
        "prova_real_gemma_16_casos": prova_real,
    }


def _criar_preditor_real(ckpt_path: Path, modelo_dir: Path, config_path: Path) -> Callable[[str], Any]:
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from epidemai.nlu.contrato_nlu_unificado import EntradaNLU
    from epidemai.nlu.decodificacao_nlu import LimiaresNLU
    from epidemai.nlu.inferencia_nlu import inferir_preparado
    from epidemai.nlu.modelo_nlu import ModeloNLU
    from epidemai.nlu.tokens_nlu import preparar_entrada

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
    modelo.float().eval()
    lim = LimiaresNLU.model_validate(ckpt["limiares"])
    dag = bool(cfg.get("decodificacao_dag", False))
    dag_global = bool(cfg.get("decodificacao_global_dag", False))
    absorver = bool(cfg.get("absorver_spans_ponte", False))
    fallback = bool(cfg.get("fallback_por_componente", False))

    def predizer(pergunta: str) -> Any:
        entrada = EntradaNLU(pergunta=pergunta, historico=[])
        tokens = preparar_entrada(entrada, tokenizer, limite=cfg["limite"], orcamento_tokens=cfg["orcamento_tokens"])
        with torch.inference_mode():
            anot, _, _ = inferir_preparado(
                modelo,
                entrada,
                tokens,
                lim,
                decodificacao_dag=dag,
                decodificacao_global_dag=dag_global,
                absorver_spans_ponte=absorver,
                fallback_por_componente=fallback,
            )
        return anot

    return predizer


def main() -> int:
    parser = argparse.ArgumentParser(description="Avalia baselines da Etapa 0 do Caminho B.")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--modelo-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--saida", type=Path, default=SAIDA_PADRAO)
    args = parser.parse_args()

    casos = carregar_casos(BENCHMARK_JSONL)
    resultado: dict[str, Any] = {
        "baseline_atual_sem_nlu": _resumo_baseline_atual(casos),
        "baseline_b_ingenuo_norberto": None,
    }
    if args.ckpt is not None:
        if args.modelo_dir is None or args.config is None:
            raise ValueError("--ckpt exige --modelo-dir e --config")
        preditor = _criar_preditor_real(args.ckpt, args.modelo_dir, args.config)
        resultado["baseline_b_ingenuo_norberto"] = agregar_resultados_nlu(casos, preditor)

    args.saida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(resultado, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
