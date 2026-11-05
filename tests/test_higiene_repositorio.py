"""Artefatos reproduzíveis não podem ser versionados."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
PROIBIDAS = (".db", ".npy", ".blob")


def _rastreados() -> list[str]:
    if not (RAIZ / ".git").exists():
        pytest.skip("teste de higiene exige checkout Git ativo")
    try:
        saida = subprocess.check_output(["git", "ls-files"], cwd=RAIZ, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("git indisponível no ambiente de teste")
    return saida.splitlines()


def test_sem_artefatos_binarios_versionados() -> None:
    ruins = [f for f in _rastreados() if f.endswith(PROIBIDAS)]
    assert ruins == [], f"artefatos versionados: {ruins}"


def test_sem_pycache_versionado() -> None:
    ruins = [f for f in _rastreados() if "__pycache__" in f]
    assert ruins == [], f"cache versionado: {ruins}"
