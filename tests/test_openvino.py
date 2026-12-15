import json
import hashlib
import sqlite3
import pytest


def test_exportacao_recusa_diretorio_nao_vazio(tmp_path):
    from epidemai.rag.recuperacao.openvino_export import exportar_embedder_int8

    destino = tmp_path / "modelo"
    destino.mkdir()
    (destino / "openvino_model_int8.xml").write_text("modelo anterior")
    with pytest.raises(FileExistsError):
        exportar_embedder_int8(tmp_path / "banco.db", tmp_path / "gabarito.json", destino)
    assert (destino / "openvino_model_int8.xml").read_text() == "modelo anterior"


def test_metadados_registram_hashes_e_versoes_dos_artefatos(tmp_path):
    from epidemai.rag.recuperacao.openvino_export import metadados_exportacao

    banco = tmp_path / "corpus.db"
    gabarito = tmp_path / "ouro.json"
    modelo = tmp_path / "modelo"
    modelo.mkdir()
    with sqlite3.connect(banco) as con:
        con.execute("CREATE TABLE chunks (id INTEGER, texto TEXT)")
        con.execute("INSERT INTO chunks VALUES (1, 'corpus')")
    gabarito.write_bytes(b"gabarito")
    (modelo / "openvino_model_int8.xml").write_bytes(b"xml")
    (modelo / "openvino_model_int8.bin").write_bytes(b"pesos")
    (modelo / "tokenizer.json").write_bytes(b"tokenizador")
    meta = metadados_exportacao(banco, gabarito, modelo, "org/modelo", "abc123", 3)
    digest = lambda b: hashlib.sha256(b).hexdigest()
    assert len(meta["corpus_sha256"]) == 64
    assert meta["corpus_snapshot"] == "sqlite-backup"
    assert meta["gabarito_sha256"] == digest(b"gabarito")
    assert meta["artefatos_sha256"]["openvino_model_int8.bin"] == digest(b"pesos")
    assert meta["artefatos_sha256"]["tokenizer.json"] == digest(b"tokenizador")
    assert meta["model_revision"] == "abc123"
    assert meta["calibration_samples"] == 3
    assert {"nncf", "openvino", "optimum-intel", "transformers"} <= meta["dependencies"].keys()


def test_metadados_hash_inclui_dados_ainda_no_wal(tmp_path):
    from epidemai.rag.recuperacao.openvino_export import metadados_exportacao

    banco = tmp_path / "corpus.db"
    gabarito = tmp_path / "ouro.json"
    modelo = tmp_path / "modelo"
    modelo.mkdir()
    gabarito.write_bytes(b"{}")
    con = sqlite3.connect(banco)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE chunks (id INTEGER, texto TEXT)")
    con.execute("INSERT INTO chunks VALUES (1, 'primeiro')")
    con.commit()
    antes = metadados_exportacao(banco, gabarito, modelo, "m", None, 0)
    con.execute("INSERT INTO chunks VALUES (2, 'segundo')")
    con.commit()
    depois = metadados_exportacao(banco, gabarito, modelo, "m", None, 0)
    con.close()
    assert antes["corpus_sha256"] != depois["corpus_sha256"]


def test_metadados_incluem_exclusoes_ouro_e_estatisticas_dos_pares(tmp_path):
    from epidemai.rag.recuperacao.openvino_export import metadados_exportacao

    banco = tmp_path / "corpus.db"
    with sqlite3.connect(banco) as con:
        con.execute("CREATE TABLE chunks (id INTEGER, texto TEXT)")
    gabarito = tmp_path / "ouro.json"
    gabarito.write_text(
        json.dumps([
            {"pergunta": "p1", "gabarito": [10, 2]},
            {"pergunta": "p2", "gabarito": [5, 2]},
        ]),
        encoding="utf-8",
    )
    modelo = tmp_path / "modelo"
    modelo.mkdir()
    pares = [("p1", "abc" * 10), ("p2", "xyz" * 50)]
    meta = metadados_exportacao(banco, gabarito, modelo, "m", None, len(pares), pares=pares)
    assert meta["gold_exclusions"] == [2, 5, 10]
    assert meta["calibration_stats"] == {
        "min_chars": 30,
        "max_chars": 150,
        "median_chars": 90.0,
    }


def test_openvino_export_cli_help_executa_sem_import_error() -> None:
    import subprocess
    import sys

    res = subprocess.run(
        [sys.executable, "src/epidemai/rag/recuperacao/openvino_export.py", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
