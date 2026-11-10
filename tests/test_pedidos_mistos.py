import pytest
from pydantic import ValidationError

from experiments.dataset_analitico.pedidos_mistos import Componente, PedidoMisto


def test_cadeia_profunda_pode_ser_validada_e_resolvida_sem_recursao():
    from experiments.dataset_analitico.resolucao_mista import resolver_pedido
    n = 1100
    pedido = PedidoMisto(texto="pedido", componentes=[
        comp(str(i), [str(i + 1)] if i < n - 1 else []) for i in range(n)
    ])
    itens = resolver_pedido(pedido, resultados={str(n - 1): "fim"})
    assert len(itens) == n
    assert itens[0]["estado"] == "bloqueado"
    assert itens[-2]["estado"] == "aguardando_resultado"
    assert itens[-1]["estado"] == "resultado"


def comp(id, depende_de=None):
    return Componente(id=id, texto="pedido", decisao="executar", justificativa="razão",
                      depende_de=depende_de or [])


def test_grafo_valido_e_decomposicao_ambigua():
    pedido = PedidoMisto(texto="pedido", componentes=[comp("a"), comp("b", ["a"])])
    assert pedido.componentes[1].depende_de == ["a"]
    assert PedidoMisto(texto="pedido", componentes=[], esclarecimento_decomposicao="Qual parte?")


@pytest.mark.parametrize("componentes", [
    [comp("a"), comp("a")],
    [comp("a", ["a"])],
    [comp("a", ["inexistente"])],
    [comp("a", ["b"]), comp("b", ["c"]), comp("c", ["a"])],
    [comp("a"), comp("b", ["a", "a"])],
])
def test_rejeita_grafo_invalido(componentes):
    with pytest.raises(ValidationError):
        PedidoMisto(texto="pedido", componentes=componentes)


@pytest.mark.parametrize("componentes,esclarecimento", [([], None), ([comp("a")], "Qual?"), ([], "  ")])
def test_rejeita_decomposicao_incoerente(componentes, esclarecimento):
    with pytest.raises(ValidationError):
        PedidoMisto(texto="pedido", componentes=componentes, esclarecimento_decomposicao=esclarecimento)


@pytest.mark.parametrize("campo", ["id", "texto", "justificativa"])
def test_rejeita_componentes_com_texto_vazio(campo):
    dados = dict(id="a", texto="texto", decisao="executar", justificativa="razão", depende_de=[])
    dados[campo] = "  "
    with pytest.raises(ValidationError):
        Componente(**dados)
