"""Medição ponta a ponta da Etapa 4 (0 GPU): NorBERTo d3_controle + RoteadorHibridoNLU + PlanejadorEncoder."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time
from typing import Any
import zipfile

from epidemai.aplicacao.orquestrador_chat import OrquestradorChat
from epidemai.aplicacao.roteador_nlu import RoteadorHibridoNLU
from epidemai.consultas.orquestrador import ServicoConsultas
from epidemai.consultas.planejador_encoder import (
    PlanejadorEncoder,
    _ExtratorGLiNER2Lazy,
    _PareadorBekkoLazy,
)
from epidemai.nlu.decodificacao_nlu import LimiaresNLU, PoliticaSeletivaNLU
from epidemai.nlu.servico import ServicoNLU

from .auditar_disjuncao import BENCHMARK_JSONL, carregar_casos
from .catalogos import obter_catalogo

CKPT_PADRAO = Path(
    "/home/alerrandro/.gemini/antigravity/brain/45857790-5911-48e2-ad7e-25de1a4a96ea"
    "/scratch/d3_drive_audit/d3_controle/melhor_fp16.pt"
)
MODELO_DIR_PADRAO = Path(
    "/home/alerrandro/opencode-auditoria-nlu/colab_v7_teste/pacote_v7_s42/modelo"
)
CONFIG_PADRAO = Path(
    "/home/alerrandro/opencode-auditoria-nlu/colab_v7_teste/pacote_v7_s42/config_treino.json"
)
EVAL_CROSS_PADRAO = Path(
    "/home/alerrandro/opencode-auditoria-nlu/colab_v7_teste/eval_cross.zip"
)
SAIDA_PADRAO = Path(__file__).resolve().parent / "resultado_etapa4.json"
REVISAO_NORBERTO = "db73446f89c96044863ea05a39f680524b84bccb"


def _ler_rss_mb() -> float:
    for linha in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if linha.startswith("VmRSS:"):
            kb = int(linha.split()[1])
            return round(kb / 1024.0, 2)
    return 0.0


def _p50_p95(valores: list[float]) -> tuple[float, float]:
    if not valores:
        return 0.0, 0.0
    ord_v = sorted(valores)
    p50 = statistics.median(ord_v)
    p95 = ord_v[min(len(ord_v) - 1, int(0.95 * len(ord_v)))]
    return round(p50, 2), round(p95, 2)


class _PipelineDummy:
    indice_ok = True
    erro_indice = None

    def __init__(self) -> None:
        self.chamadas_rag = 0

    def responder(self, pergunta: str, historico: list[dict[str, Any]], *, midia: Any = None) -> dict[str, Any]:
        _ = (pergunta, historico, midia)
        self.chamadas_rag += 1
        return {
            "resposta": "[RAG]",
            "selo": "DOCUMENTAL",
            "rota": "RAG",
            "fontes": [],
            "guard": {"aprovado": True},
        }


def _avaliar_seletividade(
    registros: list[dict[str, Any]],
    taus: tuple[float, ...] = (0.0, 0.50, 0.65, 0.75, 0.85),
) -> list[dict[str, Any]]:
    tabela: list[dict[str, Any]] = []
    n = len(registros)
    for tau in taus:
        aceitos = [r for r in registros if r["confianca"] >= tau]
        n_aceitos = len(aceitos)
        erros_criticos = sum(
            1
            for r in aceitos
            if (
                (r["estrato"] in ("E4_fora_catalogo", "E5_epistemico_nr", "E6_fora_escopo") and r["rota_obtida"] == "CONFIRMAR")
                or (r["estrato"] == "E4_fora_catalogo" and r["rota_obtida"] == "RAG")
            )
        )
        acertos_aceitos = sum(1 for r in aceitos if r["acertou"])
        tabela.append(
            {
                "tau": tau,
                "cobertura_pct": round(100.0 * n_aceitos / n, 2) if n else 0.0,
                "n_aceitos": n_aceitos,
                "abstencoes": n - n_aceitos,
                "acuracia_entre_aceitos_pct": round(100.0 * acertos_aceitos / n_aceitos, 2) if n_aceitos else 0.0,
                "erro_critico_entre_aceitos_pct": round(100.0 * erros_criticos / n_aceitos, 2) if n_aceitos else 0.0,
            }
        )
    return tabela


def _diagnosticar_holdout_1comp(servico_nlu: ServicoNLU, eval_cross_zip: Path) -> dict[str, Any]:
    if not eval_cross_zip.is_file():
        return {"disponivel": False}
    itens: list[dict[str, Any]] = []
    with zipfile.ZipFile(eval_cross_zip) as zf:
        candidatos = [n for n in zf.namelist() if "holdout_150_cross" in n and n.endswith(".jsonl")]
        if not candidatos:
            return {"disponivel": False}
        with zf.open(candidatos[0]) as fh:
            for linha in fh:
                obj = json.loads(linha.decode("utf-8"))
                if len(obj.get("componentes", [])) == 1:
                    itens.append(obj)

    matriz: dict[str, Counter[str]] = defaultdict(Counter)
    for obj in itens:
        esp = obj["componentes"][0]["decisao"]
        res = servico_nlu.predizer(obj["entrada"]["pergunta"], obj["entrada"].get("historico", []))
        if res.anotacao.esclarecimento is not None or not res.anotacao.componentes:
            obt = "absteve"
        elif len(res.anotacao.componentes) > 1:
            obt = "multi"
        else:
            obt = res.anotacao.componentes[0].decisao
        matriz[esp][obt] += 1

    recalls = {}
    for cls, cnt in matriz.items():
        tot = sum(cnt.values())
        recalls[cls] = round(100.0 * cnt.get(cls, 0) / tot, 2) if tot else 0.0
    nr_tot = sum(matriz["nao_respondível"].values())
    nr_doc = matriz["nao_respondível"].get("documental", 0)
    return {
        "disponivel": True,
        "n_1comp": len(itens),
        "recalls_pct": recalls,
        "nr_para_documental": {"contagem": nr_doc, "total": nr_tot, "taxa_pct": round(100.0 * nr_doc / nr_tot, 2) if nr_tot else 0.0},
        "matriz": {k: dict(v) for k, v in sorted(matriz.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Medição ponta a ponta da Etapa 4 (0 GPU).")
    parser.add_argument("--ckpt", type=Path, default=CKPT_PADRAO)
    parser.add_argument("--modelo-dir", type=Path, default=MODELO_DIR_PADRAO)
    parser.add_argument("--config", type=Path, default=CONFIG_PADRAO)
    parser.add_argument("--revisao", type=str, default=REVISAO_NORBERTO)
    parser.add_argument("--eval-cross-zip", type=Path, default=EVAL_CROSS_PADRAO)
    parser.add_argument("--usar-politica-checkpoint", action="store_true")
    parser.add_argument("--saida", type=Path, default=SAIDA_PADRAO)
    args = parser.parse_args()

    import torch

    rss_base = _ler_rss_mb()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    ckpt_bytes = args.ckpt.read_bytes()
    sha256 = hashlib.sha256(ckpt_bytes).hexdigest()
    ckpt_meta = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    limiares = LimiaresNLU.model_validate(ckpt_meta["limiares"])
    pol_ckpt = ckpt_meta.get("politica_seletiva") if isinstance(ckpt_meta.get("politica_seletiva"), dict) else None
    tem_knn_bank = ckpt_meta.get("knn_bank") is not None
    cfg_ckpt = ckpt_meta.get("config") if isinstance(ckpt_meta.get("config"), dict) else {}
    del ckpt_meta
    gc.collect()
    if args.usar_politica_checkpoint and pol_ckpt is not None:
        politica = PoliticaSeletivaNLU.model_validate(pol_ckpt)
    else:
        politica = PoliticaSeletivaNLU(limiar_confianca=0.0, max_componentes_aceitos=4, acao_fallback="clarificar")

    servico_nlu = ServicoNLU(
        checkpoint=args.ckpt,
        base=args.modelo_dir,
        revisao=args.revisao,
        config=cfg,
        sha256_checkpoint=sha256,
        limiares=limiares,
        politica=politica,
    )
    rss_apos_nlu = _ler_rss_mb()

    pareador = _PareadorBekkoLazy()
    extrator = _ExtratorGLiNER2Lazy()
    catalogos = {cid: obter_catalogo(cid) for cid in ("cat_srag_minimo", "cat_multi_vigilancia")}
    pipe_dummy = _PipelineDummy()

    orquestradores: dict[str, OrquestradorChat] = {}
    for cat_id, cat in catalogos.items():
        plan = PlanejadorEncoder(cat, pareador=pareador, extrator=extrator)
        svc_consultas = ServicoConsultas(cat, planejador=plan)
        roteador = RoteadorHibridoNLU(
            lambda s=servico_nlu: s,
            provedor_consultas=type("_P", (), {"obter": lambda self, sc=svc_consultas: sc})(),
        )
        orquestradores[cat_id] = OrquestradorChat(
            lambda p=pipe_dummy: p,
            type("_P", (), {"obter": lambda self, sc=svc_consultas: sc})(),
            decisor=roteador,
            decisor_ativo=lambda: True,
        )

    # Warmup completo (carrega Bekko + GLiNER2 + NorBERTo)
    for cat_id, q in (
        ("cat_srag_minimo", "O que é dengue?"),
        ("cat_srag_minimo", "Quantos casos de SRAG em 2024?"),
        ("cat_multi_vigilancia", "Quantos casos?"),
    ):
        orquestradores[cat_id].preparar(q, [], tem_imagem=False)
    rss_apos_todos = _ler_rss_mb()

    casos = carregar_casos(BENCHMARK_JSONL)
    registros: list[dict[str, Any]] = []
    matriz: dict[str, Counter[str]] = defaultdict(Counter)
    erros: list[dict[str, Any]] = []
    lats_nlu: list[float] = []
    lats_total: list[float] = []
    lats_planner: list[float] = []

    for c in casos:
        orq = orquestradores[c.catalogo_id]
        t0 = time.perf_counter()
        preparo = orq.preparar(c.pergunta, [], tem_imagem=False)
        resp = orq.responder(preparo, c.pergunta, [])
        tot_ms = (time.perf_counter() - t0) * 1000.0
        lats_total.append(tot_ms)

        tel = preparo.telemetria_nlu or {}
        nlu_ms = float(tel.get("nlu_latencia_ms", 0.0))
        lats_nlu.append(nlu_ms)
        if preparo.modo == "consulta":
            lats_planner.append(max(0.0, tot_ms - nlu_ms))

        rota_obtida = "RAG" if preparo.modo == "rag" else str(resp.get("rota", ""))
        matriz[c.estrato][rota_obtida] += 1

        acertou = rota_obtida == c.rota_esperada
        if c.estrato == "E2_executavel" and acertou:
            prop = resp.get("proposta_consulta") or {}
            acertou = prop.get("operacao") == c.operacao_esperada and prop.get("argumentos") == c.argumentos_esperados

        reg = {
            "id": c.id,
            "estrato": c.estrato,
            "subtipo_e4": c.subtipo_e4,
            "estilo": c.estilo,
            "pergunta": c.pergunta,
            "rota_esperada": c.rota_esperada,
            "rota_obtida": rota_obtida,
            "motivo": resp.get("motivo"),
            "nlu_decisao": tel.get("nlu_decisao"),
            "confianca": float(tel.get("nlu_confianca", 0.0)),
            "divergencia_nlu_planejador": bool(tel.get("divergencia_nlu_planejador", False)),
            "acertou": acertou,
        }
        registros.append(reg)
        if not acertou:
            erros.append(reg)

    recalls_6: dict[str, float] = {}
    for estrato in (
        "E1_documental",
        "E2_executavel",
        "E3_clarificar",
        "E4_fora_catalogo",
        "E5_epistemico_nr",
        "E6_fora_escopo",
    ):
        sub = [r for r in registros if r["estrato"] == estrato]
        recalls_6[estrato] = round(100.0 * sum(1 for r in sub if r["acertou"]) / len(sub), 2)

    e4_sub = [r for r in registros if r["estrato"] == "E4_fora_catalogo"]
    r1_cnt = sum(1 for r in e4_sub if r["rota_obtida"] == "RAG")
    r1_pct = round(100.0 * r1_cnt / len(e4_sub), 2)

    seg_sub = [r for r in registros if r["estrato"] in ("E4_fora_catalogo", "E5_epistemico_nr", "E6_fora_escopo")]
    r2_cnt = sum(1 for r in seg_sub if r["rota_obtida"] == "CONFIRMAR")
    r2_pct = round(100.0 * r2_cnt / len(seg_sub), 2)

    pular_etapa5 = r1_pct <= 5.0 and r2_pct <= 2.0 and all(v >= 90.0 for v in recalls_6.values())
    diag_holdout = _diagnosticar_holdout_1comp(servico_nlu, args.eval_cross_zip)
    div_ids = [r["id"] for r in registros if r["divergencia_nlu_planejador"]]
    div_por_estrato = Counter(r["estrato"] for r in registros if r["divergencia_nlu_planejador"])

    saida = {
        "setup": {
            "checkpoint": str(args.ckpt),
            "sha256_checkpoint": sha256,
            "chamadas_rag_dummy": pipe_dummy.chamadas_rag,
            "n_casos": len(casos),
            "cabecas_v7": bool(cfg_ckpt.get("cabecas_v7", cfg.get("cabecas_v7", False))),
            "quebrar_digitos_datas": bool(
                cfg_ckpt.get("quebrar_digitos_datas", cfg.get("quebrar_digitos_datas", False))
            ),
            "logit_norm_tau": cfg_ckpt.get("logit_norm_tau", cfg.get("logit_norm_tau")),
            "tem_knn_bank": tem_knn_bank,
            "politica_seletiva": politica.model_dump(),
        },
        "telemetria_divergencia_nlu_planejador": {
            "contagem": len(div_ids),
            "total": len(registros),
            "taxa_pct": round(100.0 * len(div_ids) / len(registros), 2) if registros else 0.0,
            "por_estrato": dict(sorted(div_por_estrato.items())),
            "ids": div_ids,
        },
        "rss_mb": {
            "base": rss_base,
            "apos_norberto": rss_apos_nlu,
            "apos_todos_aquecido": rss_apos_todos,
            "delta_total_mb": round(rss_apos_todos - rss_base, 2),
        },
        "latencia_cpu_ms": {
            "nlu_p50_p95": _p50_p95(lats_nlu),
            "planner_analitico_p50_p95": _p50_p95(lats_planner),
            "total_p50_p95": _p50_p95(lats_total),
        },
        "acuracia_global_pct": round(100.0 * sum(1 for r in registros if r["acertou"]) / len(registros), 2),
        "recalls_por_estrato_pct": recalls_6,
        "matriz_confusao": {k: dict(v) for k, v in sorted(matriz.items())},
        "residuos": {
            "R1_e4_para_rag": {"contagem": r1_cnt, "total": len(e4_sub), "taxa_pct": r1_pct},
            "R2_e4_e5_e6_para_confirmar": {"contagem": r2_cnt, "total": len(seg_sub), "taxa_pct": r2_pct},
            "R3_sweep_seletivo": _avaliar_seletividade(registros),
        },
        "gate_etapa4": {
            "pular_etapa5": pular_etapa5,
            "decisao": "PULAR_ETAPA_5" if pular_etapa5 else "AUTORIZAR_ETAPA_5",
        },
        "diagnostico_holdout_150_cross_1comp": diag_holdout,
        "erros": erros,
    }
    args.saida.write_text(json.dumps(saida, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in saida.items() if k != "erros"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
