"""Mede o pipeline real com reranker injetado somente neste processo."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.metadata
import os
import subprocess
import time
from pathlib import Path

from experiments.avaliar import (_commit_atual, _gravar_json_atomico, _identidade_indice,
    _percentis, aplicar_assinaturas_baseline, carregar_casos, validar_gabarito_por_conteudo)
from experiments.reranker_backends import criar
from epidemai.core.config import Settings
from epidemai.rag.pipeline import RagPipeline
from epidemai.rag.recuperacao.retriever import RetrievalTrace


def _memoria() -> dict[str, int]:
    valores = {}
    with open("/proc/self/status", encoding="utf-8") as arquivo:
        for linha in arquivo:
            nome, _, valor = linha.partition(":")
            if nome in {"VmRSS", "VmHWM"}:
                valores[nome] = int(valor.split()[0])
    return valores


def executar(db: Path, gabarito: Path, assinaturas: Path, variante: str,
             artefato: Path, cache: Path) -> dict:
    casos = carregar_casos(gabarito)
    if not casos:
        raise ValueError("nenhum caso ativo")
    aplicar_assinaturas_baseline(casos, assinaturas)
    manifesto = validar_gabarito_por_conteudo(db, casos)
    cfg = dataclasses.replace(Settings(), index_db=db, cache_dir=cache,
                              rerank_engine="cross-encoder")
    pipeline = RagPipeline(cfg, carregar_modelo=False)
    retriever = pipeline._retriever
    if retriever is None:
        raise RuntimeError(pipeline.erro_indice or "índice indisponível")
    original_ce = retriever._ce
    motor = None
    def ce(nome, trust, max_len, dtype=None):
        nonlocal motor
        if nome != cfg.cross_encoder_model:
            return original_ce(nome, trust, max_len, dtype)
        if motor is None:
            motor = criar(variante, nome, artefato, max_len)
        return motor
    retriever._ce = ce
    try:
        inicio = time.perf_counter()
        pipeline.recuperar("aquecimento independente para vigilância em saúde", trace=RetrievalTrace())
        cold = (time.perf_counter() - inicio) * 1000
        retriever.carregar_embeddings()
        retriever.warmup_reranker()
        rss_warm = _memoria().get("VmRSS")
        detalhes, tempos = [], []
        for caso in casos:
            trace = RetrievalTrace()
            inicio = time.perf_counter()
            hits = pipeline.recuperar(caso.pergunta, trace=trace)
            pipeline._empacotar(caso.pergunta, hits, trace=trace)
            latencia = (time.perf_counter() - inicio) * 1000
            tempos.append(latencia)
            ids = [h.chunk_id for h in hits]
            detalhes.append({"pergunta": caso.pergunta, "gabarito": caso.gabarito,
                "recuperados": ids, "contexto": trace.contexto,
                "contexto_sucesso": bool(set(caso.gabarito) & set(trace.contexto)),
                "latencia_ms": latencia,
                "trace": dataclasses.asdict(trace)})
        memoria = _memoria()
        versoes = {}
        for package in ("torch", "onnxruntime", "openvino", "optimum-onnx", "optimum-intel", "sentence-transformers", "numpy"):
            try: versoes[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError: versoes[package] = None
        import torch
        from huggingface_hub import try_to_load_from_cache
        source = try_to_load_from_cache(cfg.cross_encoder_model, "config.json")
        source_path = Path(source) if isinstance(source, str) else None
        revision = source_path.parent.name if source_path and source_path.parent.parent.name == "snapshots" else "unknown"
        arquivos = []
        if variante != "pytorch-fp32" and artefato.is_dir():
            arquivos = [p for p in artefato.rglob("*") if p.is_file() and p.suffix in {".onnx", ".xml", ".bin"}]
        hashes = {}
        for arquivo in arquivos:
            digest = hashlib.sha256()
            with arquivo.open("rb") as f:
                for bloco in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(bloco)
            hashes[str(arquivo.relative_to(artefato))] = digest.hexdigest()
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        config = {k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(cfg).items()}
        return {"complete": True, "variant": variante, "commit": _commit_atual(),
            "dirty": bool(status.stdout), "indice": _identidade_indice(pipeline),
            "model_revision": revision, "model_artifact_hashes": hashes,
            "configuracao": config, "batch_size": 8, "versoes": versoes,
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "threads": {"torch_intra": torch.get_num_threads(), "torch_inter": torch.get_num_interop_threads(),
                "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                "ort_effective": "unknown", "blas_effective": "unknown"},
            "gabarito_sha256": hashlib.sha256(gabarito.read_bytes()).hexdigest() if gabarito.is_file() else "unknown",
            "assinaturas_gabarito": manifesto, "cold_ms": cold,
            "rss_kib": {"aquecido": rss_warm, "pos_workload": memoria.get("VmRSS"), "pico": memoria.get("VmHWM")},
            "latencia_ms": _percentis(tempos), "perguntas": detalhes}
    finally:
        retriever.fechar()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("db", "gabarito", "assinaturas", "artefato", "cache", "saida"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--variante", required=True)
    args = parser.parse_args()
    _gravar_json_atomico(args.saida, executar(args.db, args.gabarito, args.assinaturas,
                                             args.variante, args.artefato, args.cache))
