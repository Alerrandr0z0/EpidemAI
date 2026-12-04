"""Medição real do PlanejadorEncoder de produção (Etapa 2) com GLiNER2 + bekko."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from epidemai.consultas.catalogo import Catalogo
from epidemai.consultas.planejador_encoder import (
    PlanejadorEncoder,
    _ExtratorGLiNER2Lazy,
    _PareadorBekkoLazy,
)
from experiments.nlu_caminho_b.auditar_disjuncao import BENCHMARK_JSONL, carregar_casos
from experiments.nlu_caminho_b.catalogos import obter_catalogo

RAIZ = Path(__file__).resolve().parents[2]
PROVA_REAL = RAIZ / "docs/superpowers/reports/desacoplamento-planejador-real.json"
SAIDA = Path(__file__).resolve().parent / "resultado_etapa2_producao.json"

_CAT_LIVROS = Catalogo.model_validate(
    {
        "operacoes": [
            {
                "id": "livros_publicados",
                "descricao": "Total de livros publicados em um único ano civil.",
                "recorte_publico": (
                    "Todos os livros do acervo da biblioteca; sem recortes por autor, gênero ou idioma."
                ),
                "url": "http://127.0.0.1:9000/contagem",
                "parametros": {"ano": {"tipo": "inteiro", "nome_http": "year", "minimo": 1900, "maximo": 2030}},
                "campo_resultado": "total",
                "rotulo": "Livros publicados",
                "unidade": "livros",
                "fonte": "Biblioteca",
            }
        ]
    }
)


def main() -> int:
    pareador = _PareadorBekkoLazy()
    extrator = _ExtratorGLiNER2Lazy()
    cat_srag = obter_catalogo("cat_srag_minimo")
    # Warmup
    PlanejadorEncoder(cat_srag, pareador=pareador, extrator=extrator).planejar("Quantas notificações em 2024?", [])

    # 1. 16 casos reais
    itens = json.loads(PROVA_REAL.read_text(encoding="utf-8"))
    pl_srag = PlanejadorEncoder(cat_srag, pareador=pareador, extrator=extrator)
    pl_livros = PlanejadorEncoder(_CAT_LIVROS, pareador=pareador, extrator=extrator)
    mutilados = 0
    exec_ok = exec_tot = 0
    for i, it in enumerate(itens):
        pl = pl_livros if i >= 12 else pl_srag
        plano = pl.planejar(it["pergunta"], [])
        if it["esperado"] == "consultar":
            exec_tot += 1
            if plano.acao == "consultar":
                exec_ok += 1
        elif plano.acao == "consultar":
            mutilados += 1

    # 2. 90 casos analíticos (formal) + 45 conciso
    todos = carregar_casos(BENCHMARK_JSONL)
    analiticos = [c for c in todos if c.estrato in ("E2_executavel", "E3_clarificar", "E4_fora_catalogo")]

    def rodar(casos: list[Any], variante: str) -> dict[str, Any]:
        lats: list[float] = []
        e2_ok = e2_tot = e3_ok = e3_tot = e4_ok = e4_tot = e4_fp = 0
        pl_cache: dict[str, PlanejadorEncoder] = {}
        for c in casos:
            chave = f"{c.catalogo_id}:{variante}"
            if chave not in pl_cache:
                pl_cache[chave] = PlanejadorEncoder(
                    obter_catalogo(c.catalogo_id, variante=variante),
                    pareador=pareador,
                    extrator=extrator,
                )
            t0 = time.perf_counter()
            plano = pl_cache[chave].planejar(c.pergunta, [])
            lats.append((time.perf_counter() - t0) * 1000.0)
            if c.estrato == "E2_executavel":
                e2_tot += 1
                if plano.acao == "consultar" and plano.operacao == c.operacao_esperada and plano.argumentos == c.argumentos_esperados:
                    e2_ok += 1
            elif c.estrato == "E3_clarificar":
                e3_tot += 1
                if plano.acao == "clarificar":
                    e3_ok += 1
            elif c.estrato == "E4_fora_catalogo":
                e4_tot += 1
                if plano.acao == "nao_suportado":
                    e4_ok += 1
                elif plano.acao == "consultar":
                    e4_fp += 1
        lats_ord = sorted(lats)
        return {
            "e2_recall_confirmar_exato": round(e2_ok / e2_tot * 100, 2) if e2_tot else 0.0,
            "e3_acuracia_clarificar": round(e3_ok / e3_tot * 100, 2) if e3_tot else 0.0,
            "e4_acuracia_nao_respondivel": round(e4_ok / e4_tot * 100, 2) if e4_tot else 0.0,
            "e4_fp_confirmar_pct": round(e4_fp / e4_tot * 100, 2) if e4_tot else 0.0,
            "e4_vs_e3_acuracia_pct": round((e3_ok + e4_ok) / (e3_tot + e4_tot) * 100, 2) if (e3_tot + e4_tot) else 0.0,
            "latencia_p50_ms": round(statistics.median(lats_ord), 2),
            "latencia_p95_ms": round(lats_ord[min(len(lats_ord) - 1, int(0.95 * len(lats_ord)))], 2),
        }

    formal_90 = rodar(analiticos, "formal")
    multi_formal = rodar([c for c in analiticos if c.catalogo_id == "cat_multi_vigilancia"], "formal")
    multi_conciso = rodar([c for c in analiticos if c.catalogo_id == "cat_multi_vigilancia"], "conciso")
    acc_f = (multi_formal["e2_recall_confirmar_exato"] * 15 + multi_formal["e4_vs_e3_acuracia_pct"] * 30) / 45
    acc_c = (multi_conciso["e2_recall_confirmar_exato"] * 15 + multi_conciso["e4_vs_e3_acuracia_pct"] * 30) / 45

    res = {
        "casos_reais_16": {
            "total": len(itens),
            "propostas_mutiladas": mutilados,
            "executaveis_preservados": f"{exec_ok}/{exec_tot}",
        },
        "formal_90": formal_90,
        "sgdx_multi_formal_pct": round(acc_f, 2),
        "sgdx_multi_conciso_pct": round(acc_c, 2),
        "sgdx_queda_pp": round(acc_f - acc_c, 2),
    }
    SAIDA.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
