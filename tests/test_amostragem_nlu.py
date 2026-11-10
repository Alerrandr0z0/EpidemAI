import platform
import random

import pytest
from pydantic import ValidationError

from experiments.dataset_analitico.amostragem_nlu import (
    Estrato,
    PlanoPopulacao,
    registrar_sorteio,
    sortear_estratos,
)

SHA = "a" * 64


def plano(**mudancas):
    dados = dict(
        versao="1.0.0",
        estratos=[Estrato(id="contagem", probabilidade=0.5), Estrato(id="tempo", probabilidade=0.5)],
        gerador_id="gerador-sintetico",
        gerador_sha256=SHA,
        semente=42,
        orcamento_tokens=2048,
        aprovado_por=None,
    )
    dados.update(mudancas)
    return PlanoPopulacao(**dados)


def test_plano_sem_aprovacao_nao_sorteia():
    with pytest.raises(ValueError, match="aprova"):
        sortear_estratos(plano(aprovado_por=None), 5)


@pytest.mark.parametrize("estratos", [
    [("a", 0.4), ("b", 0.4)],
    [("a", 0.5), ("b", 0.5 + 1e-9)],
    [("a", float("nan"))],
    [("a", 0)],
    [("a", -0.1)],
    [("a", 1.1)],
    [("a", 0.5), ("a", 0.5)],
])
def test_probabilidades_invalidas(estratos):
    with pytest.raises(ValidationError):
        plano(estratos=[Estrato(id=id_, probabilidade=p) for id_, p in estratos])


def test_sorteio_reproduzivel_e_sem_efeito_no_rng_global():
    random.seed(12345)
    antes = random.getstate()

    primeira = sortear_estratos(plano(aprovado_por="revisor-humano"), 200)
    segunda = sortear_estratos(plano(aprovado_por="revisor-humano"), 200)

    assert primeira == segunda
    assert set(primeira) <= {"contagem", "tempo"}
    assert random.getstate() == antes

    registro = registrar_sorteio(plano(aprovado_por="revisor-humano"), 200)
    assert registro["versao_python"] == platform.python_version()
    assert registro["semente"] == 42
    assert registro["n"] == 200
    assert registro["estratos"] == primeira


@pytest.mark.parametrize("n", [0, -1, True, 1.5, "2"])
def test_tamanho_de_sorteio_invalido(n):
    with pytest.raises(ValueError):
        sortear_estratos(plano(aprovado_por="revisor-humano"), n)


@pytest.mark.parametrize("campo,valor", [("semente", True), ("orcamento_tokens", "2048")])
def test_plano_recusa_coercao_de_tipos(campo, valor):
    with pytest.raises(ValueError):
        plano(**{campo: valor})


def test_lista_mutada_nao_contorna_validacao():
    p = plano(aprovado_por="usuario")
    p.estratos.clear()
    with pytest.raises(ValueError):
        sortear_estratos(p, 5)
