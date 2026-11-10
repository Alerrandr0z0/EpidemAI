import pytest

from experiments.dataset_analitico.pedidos_mistos import Componente, PedidoMisto
from experiments.dataset_analitico.resolucao_mista import resolver_pedido


def componente(id, decisao="executar", depende_de=None):
    return Componente(id=id, texto="parte", decisao=decisao, justificativa="motivo",
                      depende_de=depende_de or [])


def pedido(*componentes):
    return PedidoMisto(texto="pedido", componentes=list(componentes))


def test_resultado_e_recusa_separados():
    p = pedido(componente("contagem"), componente("causa", "fora_escopo"))
    saida = resolver_pedido(p, resultados={"contagem": "dez"})
    assert saida == [
        {"id": "contagem", "estado": "resultado", "conteudo": "dez"},
        {"id": "causa", "estado": "recusa", "conteudo": "motivo"},
    ]


def test_pendencia_bloqueia_cadeia_e_nao_independente():
    p = pedido(componente("c", depende_de=["b"]), componente("b", depende_de=["a"]),
               componente("a", "clarificar"), componente("d"))
    itens = {x["id"]: x for x in resolver_pedido(p, resultados={"d": "ok"})}
    assert itens["a"]["estado"] == "clarificacao"
    assert itens["b"]["estado"] == "bloqueado" and "a" in itens["b"]["conteudo"]
    assert itens["c"]["estado"] == "bloqueado" and "b" in itens["c"]["conteudo"]
    assert itens["d"]["estado"] == "resultado"


def test_sem_resultado_nao_fabrica_resposta():
    saida = resolver_pedido(pedido(componente("a")), resultados={})
    assert saida[0]["estado"] == "aguardando_resultado"


@pytest.mark.parametrize("resultados", [{"x": "ok"}, {"a": " "}, {"b": "ok"}])
def test_resultado_invalido_rejeitado(resultados):
    with pytest.raises(ValueError):
        resolver_pedido(pedido(componente("a"), componente("b", "fora_escopo")),
                        resultados=resultados)


def test_decomposicao_ambigua_pede_esclarecimento():
    p = PedidoMisto(texto="pedido", componentes=[], esclarecimento_decomposicao="Qual parte?")
    assert resolver_pedido(p, resultados={}) == [{
        "id": "pedido", "estado": "clarificacao_decomposicao", "conteudo": "Qual parte?"
    }]


def test_resultado_de_dependente_bloqueado_nao_e_apresentado():
    p = pedido(componente("a"), componente("b", depende_de=["a"]))
    itens = resolver_pedido(p, resultados={"b": "indevido"})
    assert itens[1]["estado"] == "bloqueado"
    assert "indevido" not in itens[1]["conteudo"]
