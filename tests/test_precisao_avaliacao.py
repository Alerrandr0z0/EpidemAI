import math

import pytest

from experiments.dataset_analitico.precisao_avaliacao import (
    intervalo_wilson,
    tamanho_conservador,
)

MARGEM = 0.05
Z_MARGINAL = 1.959963984540054
Z_SIMULTANEO_BONFERRONI = 2.4977054744123737


def meia_largura(acertos: int, total: int, *, z: float = Z_MARGINAL) -> float:
    inferior, superior = intervalo_wilson(acertos, total, z=z)
    return (superior - inferior) / 2


def test_wilson_zero_acertos_tem_limite_inferior_zero():
    inferior, superior = intervalo_wilson(0, 10)

    assert inferior == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < superior < 0.5


def test_wilson_todos_acertos_tem_limite_superior_um():
    inferior, superior = intervalo_wilson(10, 10)

    assert superior == pytest.approx(1.0, abs=1e-12)
    assert 0.5 < inferior < 1.0


def test_wilson_metade_e_simetrico():
    inferior, superior = intervalo_wilson(5, 10)

    assert inferior + superior == pytest.approx(1.0, abs=1e-12)
    assert inferior < 0.5 < superior


@pytest.mark.parametrize(
    ("acertos", "total"),
    [(-1, 10), (11, 10), (0, 0), (0, -1)],
)
def test_wilson_rejeita_contagens_invalidas(acertos: int, total: int):
    with pytest.raises(ValueError):
        intervalo_wilson(acertos, total)


@pytest.mark.parametrize("z", [0.0, -1.0, math.inf, math.nan])
def test_wilson_rejeita_z_invalido(z: float):
    with pytest.raises(ValueError):
        intervalo_wilson(5, 10, z=z)


def test_tamanho_conservador_marginal_e_381():
    assert tamanho_conservador() == 381


def test_tamanho_conservador_cobre_todas_as_contagens_possiveis():
    total = tamanho_conservador()

    assert max(meia_largura(acertos, total) for acertos in range(total + 1)) <= MARGEM + 1e-12
    assert max(meia_largura(acertos, total - 1) for acertos in range(total)) > MARGEM


def test_tamanho_conservador_simultaneo_usa_618_por_classe():
    total = tamanho_conservador(z=Z_SIMULTANEO_BONFERRONI)

    assert total == 618
    assert max(meia_largura(acertos, total, z=Z_SIMULTANEO_BONFERRONI) for acertos in range(total + 1)) <= MARGEM + 1e-12
    assert max(meia_largura(acertos, total - 1, z=Z_SIMULTANEO_BONFERRONI) for acertos in range(total)) > MARGEM


@pytest.mark.parametrize("margem", [0.0, 1.0, -0.01, 1.01, math.inf, math.nan])
def test_tamanho_conservador_rejeita_margem_invalida(margem: float):
    with pytest.raises(ValueError):
        tamanho_conservador(margem=margem)


@pytest.mark.parametrize("z", [0.0, -1.0, math.inf, math.nan])
def test_tamanho_conservador_rejeita_z_invalido(z: float):
    with pytest.raises(ValueError):
        tamanho_conservador(z=z)
