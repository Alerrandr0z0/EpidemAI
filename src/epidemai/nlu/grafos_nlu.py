"""Ordenação e classificação topológica de grafos de dependências."""

from collections import Counter, deque

TOPOLOGIAS = ("esclarecimento", "unico", "independente", "linear", "convergente", "divergente", "misto")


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


def classificar_topologia_componentes(componentes, *, esclarecimento: str | None = None) -> str:
    """Classifica o grafo ``depende_de`` sem acoplar ao modelo Pydantic."""
    if esclarecimento is not None or not componentes:
        return "esclarecimento"
    if len(componentes) == 1:
        return "unico"
    arestas = [(dep, comp.id) for comp in componentes for dep in comp.depende_de]
    if not arestas:
        return "independente"
    entrada = Counter(dst for _, dst in arestas)
    saida = Counter(src for src, _ in arestas)
    max_ent = max(entrada.values())
    max_sai = max(saida.values())
    if max_ent == 1 and max_sai == 1:
        return "linear" if len(arestas) == len(componentes) - 1 else "misto"
    if max_ent > 1 and max_sai == 1:
        return "convergente"
    if max_sai > 1 and max_ent == 1:
        return "divergente"
    return "misto"
