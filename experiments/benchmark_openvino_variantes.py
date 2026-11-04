"""Comparação experimental de variantes OpenVINO; não altera defaults do serviço."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np


def medir_variantes(pares, criar, cache_dir, repeticoes, ordem_reversa=False):
    if not pares or repeticoes < 1:
        raise ValueError("forneça pares e ao menos uma repetição")
    variantes = {
        "baseline": (False, None, 20, False),
        "latency": (True, None, 20, False),
        "batch_1": (False, None, 1, False),
        "batch_8": (False, None, 8, False),
        "comprimento": (False, None, 20, True),
        "cache": (False, cache_dir, 20, False),
    }
    resultado = {}
    itens = list(variantes.items())
    if ordem_reversa:
        itens.reverse()
    for nome, (hint, cache, batch, ordenar) in itens:
        inicio = time.perf_counter()
        motor = criar(latency_hint=hint, cache_dir=cache)
        motor.carregar()
        init_ms = (time.perf_counter() - inicio) * 1000
        latencias = []
        amostras_scores = []
        for _ in range(repeticoes):
            inicio = time.perf_counter()
            scores = np.asarray(motor.predict(pares, batch_size=batch, ordenar_por_comprimento=ordenar))
            latencias.append((time.perf_counter() - inicio) * 1000)
            amostras_scores.append(scores.tolist())
        rankings = [np.argsort(-np.asarray(s), kind="stable").tolist() for s in amostras_scores]
        ranking = rankings[0]
        resultado[nome] = {"init_ms": init_ms, "latencias_ms": latencias,
                           "scores_por_repeticao": amostras_scores, "rankings": rankings,
                           "ranking_igual": False}
        if nome == "cache":
            inicio = time.perf_counter()
            motor_reuso = criar(latency_hint=False, cache_dir=cache)
            motor_reuso.carregar()
            resultado[nome]["init_cache_reuse_ms"] = (time.perf_counter() - inicio) * 1000
    referencia = resultado["baseline"]["rankings"][0]
    for dados in resultado.values():
        dados["ranking_igual"] = all(r == referencia for r in dados["rankings"])
    return resultado


def main():
    from epidemai.openvino_reranker import OpenVinoReranker

    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", required=True, type=Path)
    parser.add_argument("--pares", required=True, type=Path,
                        help="JSON: lista de pares [pergunta, documento] para uma pergunta")
    parser.add_argument("--saida", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--repeticoes", type=int, default=3)
    parser.add_argument("--ordem-reversa", action="store_true")
    args = parser.parse_args()
    dados = args.pares.read_bytes()
    pares = json.loads(dados)
    if not pares or any(len(p) != 2 or p[0] != pares[0][0] for p in pares):
        raise ValueError("todos os pares devem pertencer à mesma pergunta")
    resultado = medir_variantes(pares, lambda **kw: OpenVinoReranker(args.modelo, **kw),
                                args.cache, args.repeticoes, args.ordem_reversa)
    relatorio = {"pares_sha256": hashlib.sha256(dados).hexdigest(),
                 "python": platform.python_version(), "plataforma": platform.platform(),
                 "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [],
                 "ordem_reversa": args.ordem_reversa,
                 "aviso": "Experimento de desenvolvimento; não demonstra generalização clínica.",
                 "variantes": resultado}
    args.saida.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
