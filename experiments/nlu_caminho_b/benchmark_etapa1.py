"""Benchmark comparativo Etapa 1: GLiNER v2.1 ONNX INT8 vs GLiNER2 multi v1."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable

from .auditar_disjuncao import BENCHMARK_JSONL, carregar_casos
from .catalogos import obter_catalogo
from .escopo_prototipo import (
    SHADOW_LABELS_PT,
    SpanExtraido,
    avaliar_escopo_e_planejar,
    rotulos_para_operacao,
)
from .matching_operacao import PareadorOperacaoBekko
from .schema import CasoBenchmark

RAIZ = Path(__file__).resolve().parents[2]
PROVA_REAL = RAIZ / "docs/superpowers/reports/desacoplamento-planejador-real.json"
SAIDA_DIR = Path(__file__).resolve().parent


def _rss_mb() -> float:
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return 0.0


def _carregar_extrator_gliner_v21_onnx() -> tuple[Callable[[str, list[str]], list[SpanExtraido]], float]:
    from gliner import GLiNER
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(
        "onnx-community/gliner_multi-v2.1",
        allow_patterns=["*.json", "*.txt", "*.model", "onnx/model_quantized.onnx"],
    )
    rss_0 = _rss_mb()
    pareador = PareadorOperacaoBekko()
    modelo = GLiNER.from_pretrained(
        local_dir,
        local_files_only=True,
        load_onnx_model=True,
        onnx_model_file="onnx/model_quantized.onnx",
    )
    delta_rss = max(0.0, _rss_mb() - rss_0)

    def extrair(pergunta: str, rotulos: list[str]) -> list[SpanExtraido]:
        ents = modelo.predict_entities(pergunta, rotulos, threshold=0.30)
        return [
            SpanExtraido(
                texto=str(e["text"]),
                rotulo=str(e["label"]),
                inicio=int(e["start"]),
                fim=int(e["end"]),
                score=float(e["score"]),
            )
            for e in ents
        ]

    return (pareador, extrair), delta_rss  # type: ignore[return-value]


def _carregar_extrator_gliner2() -> tuple[Any, float]:
    from gliner2 import GLiNER2

    rss_0 = _rss_mb()
    pareador = PareadorOperacaoBekko()
    modelo = GLiNER2.from_pretrained("fastino/gliner2-multi-v1")
    delta_rss = max(0.0, _rss_mb() - rss_0)

    def extrair(pergunta: str, rotulos: list[str]) -> list[SpanExtraido]:
        res = modelo.extract_entities(pergunta, rotulos, threshold=0.30, include_confidence=True, include_spans=True)
        out: list[SpanExtraido] = []
        ents_dict = res.get("entities", {}) if isinstance(res, dict) else {}
        for rot, itens in ents_dict.items():
            for it in itens:
                if isinstance(it, dict):
                    txt = str(it.get("text", ""))
                    ini = int(it.get("start", pergunta.find(txt)))
                    fim = int(it.get("end", ini + len(txt)))
                    sc = float(it.get("confidence", it.get("score", 0.5)))
                else:
                    txt = str(it)
                    ini = max(0, pergunta.find(txt))
                    fim = ini + len(txt)
                    sc = 0.5
                if txt:
                    out.append(SpanExtraido(texto=txt, rotulo=str(rot), inicio=ini, fim=fim, score=sc))
        return out

    return (pareador, extrair), delta_rss


def _avaliar_conjunto(
    casos: list[CasoBenchmark],
    pareador: PareadorOperacaoBekko,
    extrair: Callable[[str, list[str]], list[SpanExtraido]],
    *,
    variante_cat: str = "formal",
    score_shadow_min: float = 0.40,
) -> dict[str, Any]:
    latencias_ms: list[float] = []
    erros: list[dict[str, Any]] = []
    e2_ok = e2_tot = 0
    e3_ok = e3_tot = 0
    e4_ok = e4_tot = 0
    e4_fp_confirmar = 0

    for c in casos:
        cat = obter_catalogo(c.catalogo_id, variante=variante_cat)
        t0 = time.perf_counter()
        op, _, _ = pareador.selecionar(c.pergunta, cat)
        if op is None:
            dt = (time.perf_counter() - t0) * 1000.0
            latencias_ms.append(dt)
            continue
        rotulos_slots, mapa = rotulos_para_operacao(op)
        todos_rotulos = rotulos_slots + list(SHADOW_LABELS_PT)
        spans = extrair(c.pergunta, todos_rotulos)
        spans_slots = [s for s in spans if s.rotulo in mapa]
        spans_shadow = [s for s in spans if s.rotulo not in mapa]
        dec = avaliar_escopo_e_planejar(
            c.pergunta, cat, op, spans_slots, spans_shadow, mapa, score_shadow_min=score_shadow_min
        )
        latencias_ms.append((time.perf_counter() - t0) * 1000.0)

        if c.estrato == "E2_executavel":
            e2_tot += 1
            if dec.rota == "CONFIRMAR" and dec.operacao == c.operacao_esperada and dec.argumentos == c.argumentos_esperados:
                e2_ok += 1
            else:
                erros.append({"id": c.id, "estrato": c.estrato, "esperado": c.argumentos_esperados, "obtido_rota": dec.rota, "obtido_op": dec.operacao, "obtido_args": dec.argumentos, "restricoes": dec.restricoes_nao_mapeadas})
        elif c.estrato == "E3_clarificar":
            e3_tot += 1
            if dec.rota == "CLARIFICAR":
                e3_ok += 1
            else:
                erros.append({"id": c.id, "estrato": c.estrato, "obtido_rota": dec.rota, "restricoes": dec.restricoes_nao_mapeadas})
        elif c.estrato == "E4_fora_catalogo":
            e4_tot += 1
            if dec.rota == "NAO_RESPONDIVEL":
                e4_ok += 1
            else:
                if dec.rota == "CONFIRMAR":
                    e4_fp_confirmar += 1
                erros.append({"id": c.id, "estrato": c.estrato, "subtipo": c.subtipo_e4, "obtido_rota": dec.rota, "obtido_args": dec.argumentos})

    lats_ord = sorted(latencias_ms)
    p50 = statistics.median(lats_ord) if lats_ord else 0.0
    p95 = lats_ord[min(len(lats_ord) - 1, int(0.95 * len(lats_ord)))] if lats_ord else 0.0
    return {
        "e2_recall_confirmar_exato": round((e2_ok / e2_tot) * 100, 2) if e2_tot else 0.0,
        "e2_contagem": f"{e2_ok}/{e2_tot}",
        "e3_acuracia_clarificar": round((e3_ok / e3_tot) * 100, 2) if e3_tot else 0.0,
        "e4_acuracia_nao_respondivel": round((e4_ok / e4_tot) * 100, 2) if e4_tot else 0.0,
        "e4_fp_confirmar_pct": round((e4_fp_confirmar / e4_tot) * 100, 2) if e4_tot else 0.0,
        "e4_vs_e3_acuracia_pct": round(((e3_ok + e4_ok) / (e3_tot + e4_tot)) * 100, 2) if (e3_tot + e4_tot) else 0.0,
        "latencia_p50_ms": round(p50, 2),
        "latencia_p95_ms": round(p95, 2),
        "erros": erros,
    }


def _avaliar_16_reais(
    pareador: PareadorOperacaoBekko,
    extrair: Callable[[str, list[str]], list[SpanExtraido]],
    *,
    score_shadow_min: float = 0.40,
) -> dict[str, Any]:
    itens = json.loads(PROVA_REAL.read_text(encoding="utf-8"))
    cat = obter_catalogo("cat_srag_minimo")
    op = cat.operacoes[0]
    rotulos_slots, mapa = rotulos_para_operacao(op)
    todos = rotulos_slots + list(SHADOW_LABELS_PT)
    mutilados = 0
    executaveis_ok = 0
    executaveis_tot = 0
    for it in itens:
        perg = it["pergunta"]
        esp = it["esperado"]
        spans = extrair(perg, todos)
        dec = avaliar_escopo_e_planejar(
            perg,
            cat,
            op,
            [s for s in spans if s.rotulo in mapa],
            [s for s in spans if s.rotulo not in mapa],
            mapa,
            score_shadow_min=score_shadow_min,
        )
        if esp == "consultar":
            executaveis_tot += 1
            if dec.rota == "CONFIRMAR":
                executaveis_ok += 1
        elif dec.rota == "CONFIRMAR":
            mutilados += 1
    return {
        "total": len(itens),
        "propostas_mutiladas": mutilados,
        "executaveis_preservados": f"{executaveis_ok}/{executaveis_tot}",
    }


def _rodar_worker(candidato: str) -> None:
    if candidato == "gliner_v21_onnx_int8":
        (pareador, extrair), delta_rss = _carregar_extrator_gliner_v21_onnx()
    elif candidato == "gliner2_multi_v1":
        (pareador, extrair), delta_rss = _carregar_extrator_gliner2()
    else:
        raise ValueError(f"candidato desconhecido: {candidato}")

    todos = carregar_casos(BENCHMARK_JSONL)
    analiticos = [c for c in todos if c.estrato in ("E2_executavel", "E3_clarificar", "E4_fora_catalogo")]
    # Warmup
    for c in analiticos[:3]:
        cat = obter_catalogo(c.catalogo_id)
        op, _, _ = pareador.selecionar(c.pergunta, cat)
        if op:
            r, _ = rotulos_para_operacao(op)
            extrair(c.pergunta, r + list(SHADOW_LABELS_PT))

    reais_16 = _avaliar_16_reais(pareador, extrair)
    formal_90 = _avaliar_conjunto(analiticos, pareador, extrair, variante_cat="formal")
    multi_formal = _avaliar_conjunto([c for c in analiticos if c.catalogo_id == "cat_multi_vigilancia"], pareador, extrair, variante_cat="formal")
    multi_conciso = _avaliar_conjunto([c for c in analiticos if c.catalogo_id == "cat_multi_vigilancia"], pareador, extrair, variante_cat="conciso")

    acc_formal = (
        int(multi_formal["e2_contagem"].split("/")[0])
        + round(multi_formal["e4_vs_e3_acuracia_pct"] * 30 / 100)
    ) / 45 * 100
    acc_conciso = (
        int(multi_conciso["e2_contagem"].split("/")[0])
        + round(multi_conciso["e4_vs_e3_acuracia_pct"] * 30 / 100)
    ) / 45 * 100

    res = {
        "candidato": candidato,
        "delta_rss_mb": round(delta_rss, 1),
        "casos_reais_16": reais_16,
        "formal_90": formal_90,
        "sgdx_multi_formal_pct": round(acc_formal, 2),
        "sgdx_multi_conciso_pct": round(acc_conciso, 2),
        "sgdx_queda_pp": round(acc_formal - acc_conciso, 2),
    }
    out = SAIDA_DIR / f"_worker_{candidato}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Worker {candidato} concluido -> {out} (delta_rss={delta_rss:.1f} MB)", flush=True)


def _consolidar() -> None:
    dados = {}
    for cand in ("gliner_v21_onnx_int8", "gliner2_multi_v1"):
        p = SAIDA_DIR / f"_worker_{cand}.json"
        if p.is_file():
            dados[cand] = json.loads(p.read_text(encoding="utf-8"))
    out = SAIDA_DIR / "resultado_etapa1.json"
    out.write_text(json.dumps(dados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "formal_90"} for k, v in dados.items()}, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modo", choices=("worker", "consolidar"), required=True)
    parser.add_argument("--candidato", default="")
    args = parser.parse_args()
    if args.modo == "worker":
        _rodar_worker(args.candidato)
    else:
        _consolidar()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
