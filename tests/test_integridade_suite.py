from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
MANIFESTO_MIGRACOES = Path("docs/superpowers/reports/desacoplamento-migracoes-testes.json")
CAMINHOS_MIGRAVEIS = frozenset({
    "tests/test_api_analitico.py",
    "tests/test_integracao_nlu.py",
    "tests/test_pipeline.py",
})


def _linhas_com_caminho(diff: str):
    """Associa remoções ao caminho original; renomes não recebem exceção."""
    original = atual = None
    for linha in diff.splitlines():
        if linha.startswith("diff --git "):
            original = atual = None
        elif linha.startswith("--- "):
            original = linha[6:] if linha.startswith("--- a/") else None
            atual = None
        elif linha.startswith("+++ "):
            atual = linha[6:] if linha.startswith("+++ b/") else None
        yield original if original == atual else None, linha


def _linhas_sem_migracoes(diff: str, raiz: Path, ref_base: str) -> list[str]:
    """Exime apenas arquivos inteiros aprovados, com baseline e bytes fixados.

    Manifesto ausente/inválido ou qualquer divergência falha fechado, mesmo sem
    remoções no diff. Não muda a baseline nem autoriza o próprio gate.
    """
    try:
        manifesto = json.loads((raiz / MANIFESTO_MIGRACOES).read_text())
        if not isinstance(manifesto, dict):
            raise ValueError("manifesto deve ser objeto")
        for campo in ("reason", "user_authorization"):
            if not isinstance(manifesto.get(campo), str) or not manifesto[campo].strip():
                raise ValueError(f"manifesto sem {campo}")
        commit = manifesto.get("baseline_commit")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("baseline_commit inválido")
        base_atual = subprocess.check_output(
            ["git", "rev-parse", "--verify", ref_base], cwd=raiz, text=True,
        ).strip()
        if base_atual != commit:
            raise ValueError("baseline alterada; revisão necessária")
        entradas = manifesto.get("entries")
        if not isinstance(entradas, list) or not entradas:
            raise ValueError("entries deve ser lista não vazia")
        linhas = list(_linhas_com_caminho(diff))
        com_remocoes = {
            caminho for caminho, linha in linhas
            if linha.startswith("-") and not linha.startswith("---")
            and any(termo in linha for termo in ("def test_", "assert "))
        }
        aprovados = set()
        for entrada in entradas:
            if not isinstance(entrada, dict):
                raise ValueError("entrada deve ser objeto")
            caminho = entrada.get("path")
            # Igualdade exata exclui traversal, absolutos, aliases e o próprio gate.
            if not isinstance(caminho, str) or caminho not in CAMINHOS_MIGRAVEIS:
                raise ValueError("path não autorizado")
            if caminho in aprovados:
                raise ValueError("path duplicado")
            if caminho not in com_remocoes:
                raise ValueError("entrada sem remoção real de teste/assert")
            if not isinstance(entrada.get("reviewed_tradeoffs"), str) or not entrada["reviewed_tradeoffs"].strip():
                raise ValueError("entrada sem reviewed_tradeoffs")
            arquivo = raiz / caminho
            if arquivo.resolve() != raiz.resolve() / caminho or arquivo.is_symlink():
                raise ValueError("path não pode usar symlink")
            original = subprocess.check_output(
                ["git", "show", f"{commit}:{caminho}"], cwd=raiz,
            )
            for campo, conteudo in (
                ("original_sha256", original),
                ("approved_sha256", arquivo.read_bytes()),
            ):
                digest = entrada.get(campo)
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError(f"{campo} inválido")
                if hashlib.sha256(conteudo).hexdigest() != digest:
                    raise ValueError(f"{caminho}: {campo} divergente; revisão necessária")
            aprovados.add(caminho)
        return [linha for caminho, linha in linhas if caminho not in aprovados]
    except (OSError, subprocess.CalledProcessError, TypeError) as erro:
        raise ValueError(f"não foi possível validar manifesto de migrações: {erro}") from erro


def test_sem_remocao_de_testes_ou_asserts() -> None:
    if not (RAIZ / ".git").exists():
        pytest.skip("exige checkout git ativo")
    ref_base = None
    for ref in ("main", "origin/main"):
        try:
            subprocess.check_output(
                ["git", "rev-parse", "--verify", ref],
                cwd=RAIZ,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            ref_base = ref
            break
        except (FileNotFoundError, subprocess.CalledProcessError):
            continue
    if not ref_base:
        pytest.skip("branch base (main ou origin/main) nao encontrada")
    try:
        diff = subprocess.check_output(
            ["git", "diff", "--unified=0", ref_base, "--", "tests/"],
            cwd=RAIZ,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("git indisponivel")
    diff = "\n".join(_linhas_sem_migracoes(diff, RAIZ, ref_base))
    remocoes = [
        linha
        for linha in diff.splitlines()
        if linha.startswith("-")
        and not linha.startswith("---")
        and any(termo in linha for termo in ("def test_", "assert "))
    ]
    assert remocoes == [], f"asserções ou testes existentes foram removidos ou alterados: {remocoes}"
