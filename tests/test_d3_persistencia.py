import ast
import hashlib
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

RUNNER = Path("data/dataset_analitico/nlu_unificado/v7/auditoria/retomada_objetiva/d3/run_d3.py")


def carregar_funcoes(monkeypatch, drive):
    arvore = ast.parse(RUNNER.read_text())
    nomes = {
        "_espelhar_parcial", "_validar_drive", "_copiar_atomico",
        "_sha_arquivo", "_comando_preflight",
        "_executar_com_watchdog", "_forcar_python_u", "_publicar_resultados",
    }
    funcoes = [n for n in arvore.body if isinstance(n, ast.FunctionDef) and n.name in nomes]
    namespace = {"Path": Path, "os": os, "shutil": shutil, "hashlib": hashlib,
                 "tempfile": tempfile, "DRIVE_DST": drive}
    namespace.update(queue=queue, subprocess=subprocess, threading=threading,
                     time=time, signal=signal, RUN_TIMEOUT_S=10,
                     HEARTBEAT_SILENCE_S=5)
    exec(compile(ast.Module(body=funcoes, type_ignores=[]), str(RUNNER), "exec"), namespace)
    return namespace


def test_espelha_quando_pasta_pai_nao_existe(tmp_path, monkeypatch):
    monkeypatch.setattr(os.path, "ismount", lambda _: True)
    drive = tmp_path / "MyDrive" / "epidemai" / "e41-d3" / "controle"
    drive.parents[2].mkdir()
    ns = carregar_funcoes(monkeypatch, drive)
    origem = tmp_path / "origem"
    origem.mkdir()
    (origem / "melhor.pt").write_bytes(b"epoca 1")
    (origem / "status.json").write_text("{}")
    ns["_espelhar_parcial"](origem, tmp_path / "local", tmp_path / "log", None)
    assert (drive / "melhor.pt").read_bytes() == b"epoca 1"


def test_falha_se_drive_nao_disponivel(tmp_path, monkeypatch):
    ns = carregar_funcoes(monkeypatch, tmp_path / "ausente" / "e41-d3" / "controle")
    with pytest.raises((OSError, RuntimeError)):
        ns["_validar_drive"]()


def test_copia_interrompida_preserva_checkpoint_anterior(tmp_path, monkeypatch):
    ns = carregar_funcoes(monkeypatch, tmp_path / "drive")
    origem, destino = tmp_path / "origem", tmp_path / "destino"
    origem.write_bytes(b"epoca 2")
    destino.write_bytes(b"epoca 1")

    def interromper(*args, **kwargs):
        raise OSError("interrupcao")

    monkeypatch.setattr(os, "replace", interromper)
    with pytest.raises(OSError):
        ns["_copiar_atomico"](origem, destino)
    assert destino.read_bytes() == b"epoca 1"


def test_checkpoint_melhor_atualizado(tmp_path, monkeypatch):
    monkeypatch.setattr(os.path, "ismount", lambda _: True)
    drive = tmp_path / "MyDrive" / "epidemai" / "e41-d3" / "controle"
    ns = carregar_funcoes(monkeypatch, drive)
    origem = tmp_path / "origem"
    origem.mkdir()
    melhor = origem / "melhor.pt"
    melhor.write_bytes(b"epoca 1")
    (origem / "status.json").write_text("{}")
    ns["_espelhar_parcial"](origem, tmp_path / "local", tmp_path / "log", None)
    melhor.write_bytes(b"epoca 8 diferente")
    (origem / "status.json").write_text('{"epoca":8}')
    ns["_espelhar_parcial"](origem, tmp_path / "local", tmp_path / "log", None)
    assert (drive / "melhor.pt").read_bytes() == b"epoca 8 diferente"


def test_copia_atomica_preserva_identidade_para_evitar_recopia(tmp_path, monkeypatch):
    ns = carregar_funcoes(monkeypatch, tmp_path / "drive")
    origem, destino = tmp_path / "origem", tmp_path / "destino"
    origem.write_bytes(b"checkpoint")
    os.utime(origem, ns=(1_600_000_000_000_000_000,) * 2)
    ns["_copiar_atomico"](origem, destino)
    assert destino.read_bytes() == origem.read_bytes()
    assert destino.stat().st_mtime_ns == origem.stat().st_mtime_ns


def test_nao_recopia_quando_drive_arredonda_mtime(tmp_path, monkeypatch):
    monkeypatch.setattr(os.path, "ismount", lambda _: True)
    drive = tmp_path / "drive"
    ns = carregar_funcoes(monkeypatch, drive)
    origem = tmp_path / "origem"
    origem.mkdir()
    (origem / "ultimo.pt").write_bytes(b"checkpoint")
    (origem / "status.json").write_text("{}")
    copiar = ns["_copiar_atomico"]
    chamadas = []

    def copiar_com_arredondamento(src, dst):
        chamadas.append(dst)
        copiar(src, dst)
        mt = dst.stat().st_mtime_ns
        os.utime(dst, ns=(mt // 1_000_000_000 * 1_000_000_000,) * 2)

    ns["_copiar_atomico"] = copiar_com_arredondamento
    cache = {}
    ns["_espelhar_parcial"](origem, tmp_path / "local", tmp_path / "log", None, cache)
    total = len(chamadas)
    ns["_espelhar_parcial"](origem, tmp_path / "local", tmp_path / "log", None, cache)
    assert len(chamadas) == total
    (origem / "ultimo.pt").write_bytes(b"alterado!!")
    (origem / "status.json").write_text('{"epoca":2}')
    ns["_espelhar_parcial"](origem, tmp_path / "local", tmp_path / "log", None, cache)
    assert (drive / "ultimo.pt").read_bytes() == b"alterado!!"


def test_status_so_e_publicado_depois_dos_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(os.path, "ismount", lambda _: True)
    drive = tmp_path / "drive"
    ns = carregar_funcoes(monkeypatch, drive)
    origem = tmp_path / "origem"
    origem.mkdir()
    (origem / "ultimo.pt").write_bytes(b"epoca 4")
    (origem / "melhor.pt").write_bytes(b"epoca 4")
    (origem / "status.json").write_text('{"epoca":4}')
    drive.mkdir()
    (drive / "status.json").write_text('{"epoca":3}')
    copiar = ns["_copiar_atomico"]

    def falhar_no_checkpoint(src, dst):
        if dst == drive / "melhor.pt":
            raise OSError("Drive interrompido")
        return copiar(src, dst)

    ns["_copiar_atomico"] = falhar_no_checkpoint
    with pytest.raises(OSError, match="Drive interrompido"):
        ns["_espelhar_parcial"](origem, tmp_path / "local", tmp_path / "log", None)
    assert (drive / "status.json").read_text() == '{"epoca":3}'


def test_snapshot_nao_mistura_epocas_quando_origem_e_substituida(tmp_path, monkeypatch):
    monkeypatch.setattr(os.path, "ismount", lambda _: True)
    drive = tmp_path / "drive"
    ns = carregar_funcoes(monkeypatch, drive)
    origem = tmp_path / "origem"
    origem.mkdir()
    (origem / "ultimo.pt").write_bytes(b"epoca 4")
    (origem / "melhor.pt").write_bytes(b"epoca 4")
    (origem / "status.json").write_text('{"epoca":4}')
    copiar = ns["_copiar_atomico"]
    substituido = False

    def substituir_origem(src, dst):
        nonlocal substituido
        if not substituido:
            substituido = True
            novo = origem / "novo.pt"
            novo.write_bytes(b"epoca 5")
            os.replace(novo, origem / "ultimo.pt")
        return copiar(src, dst)

    ns["_copiar_atomico"] = substituir_origem
    ns["_espelhar_parcial"](origem, tmp_path / "local", tmp_path / "log", None)
    assert (drive / "ultimo.pt").read_bytes() == b"epoca 4"
    assert (drive / "status.json").read_text() == '{"epoca":4}'


def test_preflight_recebe_retomar_quando_checkpoint_foi_recuperado():
    ns = carregar_funcoes(None, Path("/tmp/drive"))
    comando = ["python", "-m", "treinar", "--preflight"]
    assert ns["_comando_preflight"](comando, True) == [
        "python", "-m", "treinar", "--preflight", "--retomar",
    ]
    assert ns["_comando_preflight"](comando, False) == comando


def test_espelhamento_lento_nao_bloqueia_log_do_treino(tmp_path, monkeypatch):
    ns = carregar_funcoes(monkeypatch, tmp_path / "drive")
    iniciou, liberar = threading.Event(), threading.Event()

    def espelhar(*args):
        iniciou.set()
        assert liberar.wait(5), "teste nao liberou espelhamento"
        return None

    ns["_espelhar_parcial"] = espelhar
    log = tmp_path / "treino.log"
    erros = []

    def executar():
        try:
            assert ns["_executar_com_watchdog"](
                [sys.executable, "-c", "print('[nlu] progresso', flush=True)"],
                os.environ.copy(), log, tmp_path / "status.json", tmp_path / "saida",
            ) == 0
        except BaseException as e:
            erros.append(e)

    thread = threading.Thread(target=executar)
    thread.start()
    try:
        assert iniciou.wait(2)
        limite = time.monotonic() + 2
        while time.monotonic() < limite:
            if log.exists() and "[nlu] progresso" in log.read_text():
                break
            time.sleep(0.01)
        assert "[nlu] progresso" in log.read_text()
    finally:
        liberar.set()
        thread.join(5)
    assert not thread.is_alive()
    assert not erros


def test_resultado_final_no_drive_e_resumo_publicado_por_ultimo(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    drive.mkdir()
    ns = carregar_funcoes(monkeypatch, drive)
    origem = tmp_path / "local"
    origem.mkdir()
    (origem / "melhor_fp16.pt").write_bytes(b"modelo")
    (origem / "resumo_v7.json").write_text('{"melhor_epoca":8}')
    (origem / "predicoes_dev_aprendizagem.jsonl").write_text("{}\n")
    copiar = ns["_copiar_atomico"]
    ordem = []

    def registrar(src, dst):
        ordem.append(dst.name)
        return copiar(src, dst)

    ns["_copiar_atomico"] = registrar
    ns["_publicar_resultados"](origem)
    assert (drive / "melhor_fp16.pt").read_bytes() == b"modelo"
    assert (drive / "resumo_v7.json").read_text() == '{"melhor_epoca":8}'
    assert ordem[-1] == "resumo_v7.json"
    assert (drive / "predicoes_dev_aprendizagem.jsonl").read_text() == "{}\n"
