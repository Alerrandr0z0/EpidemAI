"""Toda dependência de runtime precisa ter import real em algum lugar do repo."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

MAPA = {
    "PyStemmer": "Stemmer",
    "beautifulsoup4": "bs4",
    "sentence-transformers": "sentence_transformers",
}

PERMITIDAS = {
    "lxml": "parser passado como string ao BeautifulSoup em deepsearch.py",
    "torchvision": "docling depende; fixado no índice CPU por tool.uv.sources",
}


def _dependencias_runtime() -> list[str]:
    dados = tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))
    nomes = []
    for bruta in dados["project"]["dependencies"]:
        nome = bruta.split("[")[0].split(">")[0].split("=")[0].split("<")[0].strip()
        nomes.append(nome)
    return nomes


def _modulos_importados() -> set[str]:
    modulos: set[str] = set()
    for pasta in ("src", "experiments", "tests"):
        for arq in (RAIZ / pasta).rglob("*.py"):
            try:
                arvore = ast.parse(arq.read_text(encoding="utf-8"))
            except SyntaxError:
                continue
            for no in ast.walk(arvore):
                if isinstance(no, ast.Import):
                    modulos.update(a.name.split(".")[0] for a in no.names)
                elif isinstance(no, ast.ImportFrom) and no.module and no.level == 0:
                    modulos.add(no.module.split(".")[0])
    return modulos


def test_toda_dependencia_runtime_e_importada() -> None:
    importados = _modulos_importados()
    sem_uso = []
    for dep in _dependencias_runtime():
        if dep in PERMITIDAS:
            continue
        modulo = MAPA.get(dep, dep.replace("-", "_"))
        if modulo not in importados:
            sem_uso.append(dep)
    assert sem_uso == [], f"dependências declaradas sem import: {sem_uso}"


def test_onnxruntime_e_dependencia_de_desenvolvimento() -> None:
    dados = tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))
    runtime = dados["project"]["dependencies"]
    dev = dados["project"]["optional-dependencies"]["dev"]
    assert not any(d.startswith("onnxruntime") for d in runtime)
    assert any(d.startswith("onnxruntime") for d in dev)

