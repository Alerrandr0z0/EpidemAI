from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent


def test_sem_remocao_de_testes_ou_asserts() -> None:
    if not (RAIZ / ".git").exists():
        pytest.skip("exige checkout git ativo")
    try:
        diff = subprocess.check_output(
            ["git", "diff", "--unified=0", "main", "--", "tests/"],
            cwd=RAIZ,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("git indisponivel")
    remocoes = [
        linha
        for linha in diff.splitlines()
        if linha.startswith("-")
        and not linha.startswith("---")
        and any(termo in linha for termo in ("def test_", "assert "))
    ]
    assert remocoes == [], f"asserções ou testes existentes foram removidos ou alterados: {remocoes}"
