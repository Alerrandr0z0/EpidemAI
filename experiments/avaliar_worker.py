"""Um único processo de medição, sem comparar variantes ou publicar índice."""
from __future__ import annotations

import argparse
import dataclasses
import os
import time
from pathlib import Path

from avaliar import (
    _commit_atual,
    _configuracao,
    _gravar_json_atomico,
    _identidade_indice,
    _percentis,
    aplicar_assinaturas_baseline,
    calcular_metricas,
    carregar_casos,
    validar_gabarito_por_conteudo,
)
from epidemai.core.config import Settings
from epidemai.rag.pipeline import RagPipeline
from epidemai.rag.recuperacao.retriever import RetrievalTrace


def _memoria() -> dict[str, int]:
    valores: dict[str, int] = {}
    with open("/proc/self/status", encoding="utf-8") as arquivo:
        for linha in arquivo:
            nome, _, valor = linha.partition(":")
            if nome in {"VmRSS", "VmHWM"}:
                valores[nome] = int(valor.split()[0])
    return valores


def executar_worker(
    db: Path,
    gabarito: Path,
    assinaturas: Path,
    variante: str,
    cache_dir: Path,
    *,
    historical_control: bool = False,
) -> dict:
    if variante != "default":
        raise ValueError(f"variante desconhecida: {variante}")
    casos = carregar_casos(gabarito)
    if not casos:
        raise ValueError("nenhum caso ativo")
    aplicar_assinaturas_baseline(casos, assinaturas)
    manifesto = validar_gabarito_por_conteudo(db, casos)
    cfg = dataclasses.replace(Settings(), index_db=db, cache_dir=cache_dir)
    rss: dict[str, int | None] = {
        "imports": _memoria().get("VmRSS"),
        "apos_embeddings": None,
    }
    pipeline = RagPipeline(cfg, carregar_modelo=False)
    retriever = pipeline._retriever
    if retriever is None:
        raise RuntimeError(pipeline.erro_indice or "índice indisponível")

    original_carregar = getattr(retriever, "carregar_embeddings", None)
    if original_carregar is not None:

        def _carregar_com_rss(*args, **kwargs):
            resultado = original_carregar(*args, **kwargs)
            if rss["apos_embeddings"] is None:
                rss["apos_embeddings"] = _memoria().get("VmRSS")
            return resultado

        setattr(retriever, "carregar_embeddings", _carregar_com_rss)

    inicio = time.perf_counter()
    pipeline.recuperar(casos[0].pergunta, trace=RetrievalTrace())
    cold_ms = (time.perf_counter() - inicio) * 1000
    retriever.carregar_embeddings()
    if hasattr(retriever, "warmup_lexical"):
        retriever.warmup_lexical()
    rss["aquecido"] = _memoria().get("VmRSS")

    ranks = {}
    detalhes = []
    latencias = []
    for caso in casos:
        trace = RetrievalTrace()
        inicio = time.perf_counter()
        hits = pipeline.recuperar(caso.pergunta, trace=trace)
        pipeline._empacotar(caso.pergunta, hits, trace=trace)
        latencias.append((time.perf_counter() - inicio) * 1000)
        ids = [h.chunk_id for h in hits]
        ranks[caso.pergunta] = ids
        detalhes.append(
            {
                "pergunta": caso.pergunta,
                "gabarito": caso.gabarito,
                "recuperados": ids,
                "trace": dataclasses.asdict(trace),
            }
        )
    rss["pico"] = _memoria().get("VmHWM")
    resultado = {
        "complete": True,
        "variant": variante,
        "commit": (
            os.environ.get("EPIDEMAI_CONTROL_COMMIT", "unknown")
            if historical_control
            else _commit_atual()
        ),
        "indice": _identidade_indice(pipeline),
        "configuracao": _configuracao(cfg),
        "historical_control": historical_control,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cold_ms": round(cold_ms, 3),
        "cold_scope": "primeiro request do processo; cache de arquivos do SO não controlado",
        "latencia_ms": {"busca": _percentis(latencias)},
        "rss_kib": rss,
        "metricas": calcular_metricas(casos, ranks),
        "assinaturas_gabarito": manifesto,
        "perguntas": detalhes,
    }
    retriever.fechar()
    return resultado


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--gabarito", type=Path, required=True)
    ap.add_argument("--assinaturas", type=Path, required=True)
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--variant", choices=("default",), required=True)
    ap.add_argument("--cache", type=Path, default=Settings().cache_dir)
    ap.add_argument("--historical-control", action="store_true")
    args = ap.parse_args()
    _gravar_json_atomico(
        args.saida,
        executar_worker(
            args.db,
            args.gabarito,
            args.assinaturas,
            args.variant,
            args.cache,
            historical_control=args.historical_control,
        ),
    )
