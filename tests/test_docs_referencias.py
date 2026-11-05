"""Links para docs em código, README e Makefile precisam existir."""
from __future__ import annotations

import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PADRAO = re.compile(r"docs/[A-Za-z0-9_./-]+\.(?:md|json|pdf|txt)")
FONTES = [
    RAIZ / "README.md",
    RAIZ / "Makefile",
    *sorted((RAIZ / "src").rglob("*.py")),
    *sorted((RAIZ / "experiments").rglob("*.py")),
]


def _referencias() -> set[str]:
    refs: set[str] = set()
    for arq in FONTES:
        if arq.exists():
            refs.update(PADRAO.findall(arq.read_text(encoding="utf-8")))
    return refs


def test_referencias_de_docs_existem() -> None:
    ausentes = sorted(r for r in _referencias() if not (RAIZ / r).exists())
    assert ausentes == [], f"referências mortas: {ausentes}"
