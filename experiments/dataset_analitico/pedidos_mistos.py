"""Contrato experimental de pedidos compostos, independente da v1."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class Fechado(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Componente(Fechado):
    id: str
    texto: str
    decisao: Literal["executar", "clarificar", "fora_escopo", "nao_respondível"]
    justificativa: str
    depende_de: list[str]

    @field_validator("id", "texto", "justificativa")
    @classmethod
    def nao_vazio(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError("texto não pode ser vazio")
        return valor


class PedidoMisto(Fechado):
    texto: str
    componentes: list[Componente]
    esclarecimento_decomposicao: str | None = None

    @model_validator(mode="after")
    def validar_pedido(self):
        if not self.texto.strip():
            raise ValueError("pedido vazio")
        esclarecimento = self.esclarecimento_decomposicao
        if self.componentes:
            if esclarecimento is not None:
                raise ValueError("decomposição e esclarecimento são exclusivos")
        elif not esclarecimento or not esclarecimento.strip():
            raise ValueError("pedido sem componentes exige esclarecimento")

        componentes = {c.id: c for c in self.componentes}
        if len(componentes) != len(self.componentes):
            raise ValueError("IDs duplicados")
        visitando: set[str] = set()
        visitados: set[str] = set()

        def visitar(id: str) -> None:
            if id in visitando:
                raise ValueError("ciclo de dependências")
            if id in visitados:
                return
            visitando.add(id)
            dependencias = componentes[id].depende_de
            if len(set(dependencias)) != len(dependencias):
                raise ValueError("dependências duplicadas")
            for dependencia in dependencias:
                if dependencia not in componentes:
                    raise ValueError("dependência inexistente")
                visitar(dependencia)
            visitando.remove(id)
            visitados.add(id)

        for id in componentes:
            visitar(id)
        return self
