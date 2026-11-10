"""Ordenação de dependências iterativa, sem limite de profundidade recursiva."""

from collections import deque


def ordenar_dependencias(adjacentes: dict) -> list:
    """Retorna pré-requisitos antes de dependentes; rejeita referências/ciclos."""
    pendentes = {no: len(deps) for no, deps in adjacentes.items()}
    dependentes = {no: [] for no in adjacentes}
    for no, deps in adjacentes.items():
        if len(set(deps)) != len(deps):
            raise ValueError("dependências duplicadas")
        for dep in deps:
            if dep not in adjacentes:
                raise ValueError("dependência inexistente")
            dependentes[dep].append(no)
    prontos = deque(no for no, quantidade in pendentes.items() if quantidade == 0)
    ordem = []
    while prontos:
        no = prontos.popleft()
        ordem.append(no)
        for dependente in dependentes[no]:
            pendentes[dependente] -= 1
            if pendentes[dependente] == 0:
                prontos.append(dependente)
    if len(ordem) != len(adjacentes):
        raise ValueError("ciclo de dependências")
    return ordem
