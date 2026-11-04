import importlib.util
from pathlib import Path

import numpy as np


def test_experimento_isola_variantes_e_preserva_amostras(tmp_path):
    caminho = Path(__file__).resolve().parents[1] / "experiments/benchmark_openvino_variantes.py"
    spec = importlib.util.spec_from_file_location("bench_ov_teste", caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)

    chamadas = []

    class Motor:
        def carregar(self):
            pass
        def predict(self, pares, batch_size, ordenar_por_comprimento):
            chamadas.append((batch_size, ordenar_por_comprimento))
            return np.asarray([len(doc) for _, doc in pares], dtype=float)

    def criar(**config):
        chamadas.append(config)
        return Motor()

    resultados = modulo.medir_variantes([("q", "a"), ("q", "bbbb")], criar, tmp_path, 2)
    assert set(resultados) == {"baseline", "latency", "batch_1", "batch_8", "comprimento", "cache"}
    assert all(len(valor["latencias_ms"]) == 2 for valor in resultados.values())
    assert all(len(valor["scores_por_repeticao"]) == 2 for valor in resultados.values())
    assert all(valor["ranking_igual"] for valor in resultados.values())
    assert any(item == {"latency_hint": True, "cache_dir": None} for item in chamadas)
    assert resultados["cache"]["init_cache_reuse_ms"] >= 0
    reversa = modulo.medir_variantes([("q", "a"), ("q", "bbbb")], criar, tmp_path, 2, ordem_reversa=True)
    assert list(reversa)[0] == "cache"
    assert all(valor["ranking_igual"] for valor in reversa.values())
