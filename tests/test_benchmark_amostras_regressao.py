import importlib.util
from pathlib import Path


def test_resumo_preserva_amostras_brutas_por_worker():
    caminho = Path(__file__).resolve().parents[1] / "experiments/benchmark_estagios.py"
    spec = importlib.util.spec_from_file_location("bench_regressao", caminho)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    worker = {"perguntas": 2, "init_s": 1, "elapsed_s": 2,
              "cold_ms": 12, "total_ms": [12, 3],
              "empacotamento_ms": [1, 1], "estagios_ms": {"busca": [9, 2]},
              "contexto_chars": [100, 90], "rss_kib_pico": 20}
    resumo = bench.resumir([worker])
    assert resumo["amostras_por_worker"] == [worker]
    assert "janela_throughput" in resumo


def test_metadados_identificam_entrada_hardware_e_runtime(tmp_path):
    import sqlite3

    caminho = Path(__file__).resolve().parents[1] / "experiments/benchmark_estagios.py"
    spec = importlib.util.spec_from_file_location("bench_meta_regressao", caminho)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    db = tmp_path / "dados.db"
    with sqlite3.connect(db) as con:
        con.execute("create table dados(id integer)")
    gabarito = tmp_path / "perguntas.json"
    gabarito.write_text("[]")
    metadados = bench._metadados_ambiente(db, gabarito)
    assert len(metadados["corpus_sha256"]) == 64
    assert len(metadados["gabarito_sha256"]) == 64
    assert metadados["python"]
    assert metadados["plataforma"]
