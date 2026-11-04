from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]


def _carregar_modulo():
    caminho = RAIZ / "experiments" / "benchmark_estagios.py"
    spec = importlib.util.spec_from_file_location("benchmark_estagios_em_teste", caminho)
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo
    spec.loader.exec_module(modulo)
    return modulo


bench = _carregar_modulo()


def _worker(total, estagios, queries=2, elapsed=1.0):
    return {
        "perguntas": queries,
        "init_s": 2.0,
        "elapsed_s": elapsed,
        "cold_ms": total[0],
        "total_ms": total,
        "empacotamento_ms": [1.0] * len(total),
        "estagios_ms": estagios,
        "contexto_chars": [100] * len(total),
        "rss_kib_pico": 1024,
    }


def test_percentis_incluem_minimo_e_maximo():
    resultado = bench._percentis([10.0, 20.0, 30.0, 40.0])
    assert resultado["p50"] == 30.0
    assert resultado["max"] == 40.0
    assert resultado["min"] == 10.0
    assert resultado["n"] == 4


def test_resumo_agrega_workers_e_calcula_throughput():
    workers = [
        _worker([100.0, 50.0], {"rerank": [40.0, 30.0]}, queries=2, elapsed=1.0),
        _worker([120.0, 60.0], {"rerank": [50.0, 35.0]}, queries=2, elapsed=2.0),
    ]
    resumo = bench.resumir(workers)
    assert resumo["workers"] == 2
    assert resumo["queries"] == 4
    assert resumo["parede_s"] == 2.0
    assert resumo["throughput_qps"] == 2.0
    assert resumo["estagios_ms"]["rerank"]["n"] == 4
    assert resumo["rss_kib_soma_pico"] == 2048


def test_resumo_sem_workers_nao_divide_por_zero():
    resumo = bench.resumir([])
    assert resumo["queries"] == 0
    assert resumo["throughput_qps"] == 0.0
    assert resumo["total_ms"]["n"] == 0


def test_carregar_perguntas_respeita_limite(tmp_path):
    gabarito = tmp_path / "g.json"
    gabarito.write_text('[{"pergunta": "a"}, {"pergunta": "b"}, '
                        '{"pergunta": "c", "excluir": true}]', encoding="utf-8")
    assert bench._carregar_perguntas(gabarito, None) == ["a", "b"]
    assert bench._carregar_perguntas(gabarito, 1) == ["a"]


def test_rss_local_e_positivo():
    assert bench._rss_kib() > 0


def test_resumo_reporta_warmup_steady_state_e_memory_profile():
    workers = [
        _worker([100.0, 50.0, 48.0], {"rerank": [40.0, 20.0, 19.0]}, queries=3, elapsed=1.0),
        _worker([120.0, 60.0, 58.0], {"rerank": [50.0, 25.0, 24.0]}, queries=3, elapsed=2.0),
    ]
    resumo = bench.resumir(workers)
    assert "warmup_ms" in resumo
    assert resumo["warmup_ms"]["p50"] > 0
    assert "steady_state" in resumo
    assert resumo["steady_state"]["p50"] > 0
    assert "memory_profile" in resumo
    assert resumo["memory_profile"]["rss_kib_soma_pico"] == 2048

