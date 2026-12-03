from types import SimpleNamespace

import pytest

from experiments.dataset_analitico.treino_nlu import _mapear_tokens_componentes


def test_debertinha_aceita_apenas_pontuacao_terminal():
    componente = SimpleNamespace(id="c0", trecho=SimpleNamespace(inicio=0, fim=4))
    preparado = {"mapa_tokens": [[
        {"global": 0, "fonte": "pergunta", "inicio": 0, "fim": 5, "texto": "2021,"},
    ]]}
    assert _mapear_tokens_componentes(
        [componente], preparado, pontuacao_terminal=True,
    ) == ([1], [(0, 1)])
    with pytest.raises(ValueError):
        _mapear_tokens_componentes([componente], preparado)


def test_debertinha_nao_absorve_conteudo_lexical():
    componente = SimpleNamespace(id="c0", trecho=SimpleNamespace(inicio=0, fim=4))
    preparado = {"mapa_tokens": [[
        {"global": 0, "fonte": "pergunta", "inicio": 0, "fim": 5, "texto": "2021a"},
    ]]}
    with pytest.raises(ValueError):
        _mapear_tokens_componentes([componente], preparado, pontuacao_terminal=True)
