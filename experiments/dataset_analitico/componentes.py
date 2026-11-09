"""Árvore de supervisão reversível; não implementa encoder/decoder neural."""
from typing import Literal

from pydantic import JsonValue, StrictInt, StrictStr, model_validator

from .contratos import Exemplo, Fechado
from .exportacao import AlvoSemantico, Politica, construir_alvo, construir_entrada


class NoComponente(Fechado):
    caminho: list[StrictStr | StrictInt]
    tipo: Literal["objeto", "lista", "valor"]
    valor: JsonValue = None

    @model_validator(mode="after")
    def validar_no(self):
        if any(type(p) is int and p < 0 for p in self.caminho):
            raise ValueError("índice negativo")
        if self.tipo != "valor" and self.valor is not None:
            raise ValueError("container não recebe valor")
        if self.tipo == "valor" and isinstance(self.valor, (dict, list)):
            raise ValueError("folha não pode esconder container")
        return self


def decompor(alvo: AlvoSemantico) -> list[NoComponente]:
    nos = []

    def visitar(valor, caminho):
        tipo = "objeto" if isinstance(valor, dict) else "lista" if isinstance(valor, list) else "valor"
        nos.append(NoComponente(caminho=caminho, tipo=tipo, valor=valor if tipo == "valor" else None))
        if tipo == "objeto":
            for chave in sorted(valor):
                visitar(valor[chave], [*caminho, chave])
        elif tipo == "lista":
            for indice, item in enumerate(valor):
                visitar(item, [*caminho, indice])

    visitar(alvo.model_dump(mode="json"), [])
    return nos


def recompor(nos: list[NoComponente]) -> AlvoSemantico:
    indice = {}
    filhos = {}
    for original in nos:
        no = NoComponente.model_validate(original.model_dump())
        caminho = tuple(no.caminho)
        if caminho in indice:
            raise ValueError("caminho duplicado")
        indice[caminho] = no
        if caminho:
            filhos.setdefault(caminho[:-1], []).append(caminho[-1])
    if () not in indice or indice[()].tipo != "objeto":
        raise ValueError("raiz objeto obrigatória")
    for caminho in indice:
        if not caminho:
            continue
        pai = indice.get(caminho[:-1])
        if pai is None or pai.tipo == "valor":
            raise ValueError("pai ausente ou folha")
        if (pai.tipo == "objeto" and type(caminho[-1]) is not str) or (
            pai.tipo == "lista" and type(caminho[-1]) is not int
        ):
            raise ValueError("tipo de caminho incompatível com pai")

    def construir(caminho):
        no = indice[caminho]
        chaves = filhos.get(caminho, [])
        if no.tipo == "valor":
            return no.valor
        if no.tipo == "objeto":
            return {k: construir((*caminho, k)) for k in sorted(chaves)}
        if sorted(chaves) != list(range(len(chaves))):
            raise ValueError("índices de lista não contíguos")
        return [construir((*caminho, k)) for k in sorted(chaves)]

    return AlvoSemantico.model_validate(construir(()))


def exportar_componentes(exemplo: Exemplo, politica: Politica) -> dict[str, JsonValue]:
    return {"id": exemplo.id, "entrada": construir_entrada(exemplo, politica).model_dump(mode="json"),
            "nos": [n.model_dump(mode="json") for n in decompor(construir_alvo(exemplo))]}
