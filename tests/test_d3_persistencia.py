import ast
import hashlib
import os
import shutil
from pathlib import Path

import pytest


RUNNER = Path("data/dataset_analitico/nlu_unificado/v7/auditoria/retomada_objetiva/d3/run_d3.py")


def carregar_funcoes(monkeypatch, drive):
    arvore = ast.parse(RUNNER.read_text())
    nomes = {
        "_espelhar_parcial", "_validar_drive", "_copiar_atomico",
        "_sha_arquivo", "_comando_preflight",
    }
    funcoes = [n for n in arvore.body if isinstance(n, ast.FunctionDef) and n.name in nomes]
    namespace = {"Path": Path, "os": os, "shutil": shutil, "hashlib": hashlib, "DRIVE_DST": drive}
    exec(compile(ast.Module(body=funcoes, type_ignores=[]), str(RUNNER), "exec"), namespace)
    return namespace


def test_espelha_quando_pasta_pai_nao_existe(tmp_path, monkeypatch):
    monkeypatch.setattr(os.path, "ismount", lambda _: True)
    drive = tmp_path / "MyDrive" / "epidemai" / "e41-d3" / "controle"
    drive.parents[2].mkdir()
    ns = carregar_funcoes(monkeypatch, drive)
    origem = tmp_path / "origem"
    origem.mkdir()
    (origem / "status.json").write_text("{}")
    (origem / "melhor.pt").write_bytes(b"epoca 1")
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
    (origem / "status.json").write_text("{}")
    melhor = origem / "melhor.pt"
    melhor.write_bytes(b"epoca 1")
    ns["_espelhar_parcial"](origem, tmp_path / "local", tmp_path / "log", None)
    melhor.write_bytes(b"epoca 8 diferente")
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
    (origem / "status.json").write_text("{}")
    (origem / "ultimo.pt").write_bytes(b"checkpoint")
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
    ns["_espelhar_parcial"](origem, tmp_path / "local", tmp_path / "log", None, cache)
    assert (drive / "ultimo.pt").read_bytes() == b"alterado!!"


def test_preflight_recebe_retomar_quando_checkpoint_foi_recuperado():
    ns = carregar_funcoes(None, Path("/tmp/drive"))
    comando = ["python", "-m", "treinar", "--preflight"]
    assert ns["_comando_preflight"](comando, True) == [
        "python", "-m", "treinar", "--preflight", "--retomar",
    ]
    assert ns["_comando_preflight"](comando, False) == comando
