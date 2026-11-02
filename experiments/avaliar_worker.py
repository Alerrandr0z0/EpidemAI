"""Um único processo de medição, sem comparar variantes ou publicar índice."""
from __future__ import annotations

import argparse
import dataclasses
import os
import time
from pathlib import Path

from avaliar import (
    _commit_atual, _configuracao, _gravar_json_atomico, _identidade_indice,
    _percentis, aplicar_assinaturas_baseline, calcular_metricas, carregar_casos,
    validar_gabarito_por_conteudo,
)
from epidemai.config import Settings
from epidemai.pipeline import RagPipeline
from epidemai.retrieval import RetrievalTrace


def _memoria() -> dict[str, int]:
    valores: dict[str, int] = {}
    with open("/proc/self/status", encoding="utf-8") as arquivo:
        for linha in arquivo:
            nome, _, valor = linha.partition(":")
            if nome in {"VmRSS", "VmHWM"}:
                valores[nome] = int(valor.split()[0])
    return valores


def executar_worker(db: Path, gabarito: Path, assinaturas: Path,
                    variante: str, cache_dir: Path, *,
                    historical_control: bool = False) -> dict:
    if variante not in {"default", "hippo", "colbert"}:
        raise ValueError(f"variante desconhecida: {variante}")
    if historical_control and variante != "default":
        raise ValueError("controle histórico só aceita motor padrão")
    casos = carregar_casos(gabarito)
    if not casos:
        raise ValueError("nenhum caso ativo")
    aplicar_assinaturas_baseline(casos, assinaturas)
    manifesto = validar_gabarito_por_conteudo(db, casos)
    cfg = dataclasses.replace(
        Settings(), index_db=db, cache_dir=cache_dir,
        hippo_enabled=variante == "hippo",
        rerank_engine="colbert" if variante == "colbert" else "cross-encoder",
    )
    rss: dict[str, int | None] = {
        "imports": _memoria().get("VmRSS"),
        "apos_embeddings": None,
        "apos_reranker": None,
        "apos_hippo": None,
    }
    pipeline = RagPipeline(cfg, carregar_modelo=False)
    retriever = pipeline._retriever
    if retriever is None:
        raise RuntimeError(pipeline.erro_indice or "índice indisponível")

    def observar(metodo: str, campo: str) -> None:
        original = getattr(retriever, metodo, None)
        if original is None:
            return

        def chamada(*args, **kwargs):
            resultado = original(*args, **kwargs)
            if rss[campo] is None:
                rss[campo] = _memoria().get("VmRSS")
            return resultado
        setattr(retriever, metodo, chamada)

    observar("carregar_embeddings", "apos_embeddings")
    if variante != "colbert":
        observar("_ce", "apos_reranker")
    if variante == "hippo":
        observar("_hippo", "apos_hippo")

    inicio = time.perf_counter()
    pipeline.recuperar(casos[0].pergunta, trace=RetrievalTrace())
    cold_ms = (time.perf_counter() - inicio) * 1000
    retriever.carregar_embeddings()
    if historical_control:
        ce = retriever._ce(cfg.cross_encoder_model, cfg.rerank_trust_remote,
                           cfg.rerank_max_length)
        ce.predict([("aquecimento", "texto de aquecimento")], batch_size=1,
                   show_progress_bar=False)
    else:
        retriever.warmup_reranker()
    if variante == "colbert":
        # `_colbert` cria apenas o wrapper; o ONNX só é carregado ao pontuar.
        rss["apos_reranker"] = _memoria().get("VmRSS")
    if variante == "hippo":
        retriever._hippo()
    rss["aquecido"] = _memoria().get("VmRSS")

    ranks = {}
    detalhes = []
    latencias = []
    rerank = []
    diagnosticos_colbert = []
    for caso in casos:
        trace = RetrievalTrace()
        inicio = time.perf_counter()
        hits = pipeline.recuperar(caso.pergunta, trace=trace)
        pipeline._empacotar(caso.pergunta, hits, trace=trace)
        latencias.append((time.perf_counter() - inicio) * 1000)
        rerank.append(trace.tempos_ms.get("rerank", 0.0))
        if variante == "colbert":
            motor = getattr(retriever, "_colbert_model", None)
            if motor is not None:
                diagnosticos_colbert.append(dict(motor.diagnostico))
        ids = [h.chunk_id for h in hits]
        ranks[caso.pergunta] = ids
        detalhes.append({"pergunta": caso.pergunta, "gabarito": caso.gabarito,
                         "recuperados": ids, "trace": dataclasses.asdict(trace)})
    rss["pico"] = _memoria().get("VmHWM")
    resultado = {
        "complete": True,
        "variant": variante,
        "commit": (os.environ.get("EPIDEMAI_CONTROL_COMMIT", "unknown")
                   if historical_control else _commit_atual()),
        "indice": _identidade_indice(pipeline),
        "configuracao": _configuracao(cfg),
        "reranker": ({"engine": "cross-encoder", "model": cfg.cross_encoder_model,
                       "loaded": True, "precision": "unknown", "backend": "unknown"}
                      if historical_control else retriever.reranker_status()),
        "historical_control": historical_control,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cold_ms": round(cold_ms, 3),
        "cold_scope": "primeiro request do processo; cache de arquivos do SO não controlado",
        "latencia_ms": {"busca": _percentis(latencias), "rerank": _percentis(rerank)},
        "rss_kib": rss,
        "metricas": calcular_metricas(casos, ranks),
        "assinaturas_gabarito": manifesto,
        "perguntas": detalhes,
    }
    if variante == "colbert":
        resultado["colbert_diagnostico"] = {
            "por_pergunta": diagnosticos_colbert,
            "truncamento": "unknown",
            "nota_tokens": "quantidade de vetores retornados, não tokens originais",
        }
    retriever.fechar()
    return resultado


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--gabarito", type=Path, required=True)
    ap.add_argument("--assinaturas", type=Path, required=True)
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--variant", choices=("default", "hippo", "colbert"), required=True)
    ap.add_argument("--cache", type=Path, default=Settings().cache_dir)
    ap.add_argument("--historical-control", action="store_true")
    args = ap.parse_args()
    _gravar_json_atomico(args.saida, executar_worker(
        args.db, args.gabarito, args.assinaturas, args.variant, args.cache,
        historical_control=args.historical_control))
