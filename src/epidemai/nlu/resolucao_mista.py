"""Apresentação pura de resultados externos e limitações por componente."""

from .pedidos_mistos import PedidoMisto
from .grafos_nlu import ordenar_dependencias


def resolver_pedido(pedido: PedidoMisto, *, resultados: dict[str, str]) -> list[dict[str, str]]:
    """Resultados devem ter sido autorizados e obtidos pelo chamador externo."""
    componentes = {c.id: c for c in pedido.componentes}
    for id, resultado in resultados.items():
        if id not in componentes or componentes[id].decisao != "executar":
            raise ValueError("resultado não corresponde a componente executável")
        if not isinstance(resultado, str) or not resultado.strip():
            raise ValueError("resultado deve ser texto não vazio")

    if not pedido.componentes:
        return [{"id": "pedido", "estado": "clarificacao_decomposicao",
                 "conteudo": pedido.esclarecimento_decomposicao or ""}]

    itens: dict[str, dict[str, str]] = {}

    for id in ordenar_dependencias({id: c.depende_de for id, c in componentes.items()}):
        componente = componentes[id]
        pendentes = [dep for dep in componente.depende_de if itens[dep]["estado"] != "resultado"]
        if pendentes:
            estado, conteudo = "bloqueado", ", ".join(pendentes)
        elif componente.decisao == "clarificar":
            estado, conteudo = "clarificacao", componente.justificativa
        elif componente.decisao != "executar":
            estado, conteudo = "recusa", componente.justificativa
        elif id in resultados:
            estado, conteudo = "resultado", resultados[id]
        else:
            estado, conteudo = "aguardando_resultado", componente.justificativa
        itens[id] = {"id": id, "estado": estado, "conteudo": conteudo}
    return [itens[c.id] for c in pedido.componentes]
