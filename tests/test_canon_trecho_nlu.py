"""Testes de canonização de bordas de spans NLU."""

from __future__ import annotations

from experiments.dataset_analitico.canon_trecho_nlu import (
    chave_canonica,
    normalizar_trecho,
    trecho_canonico,
)
from experiments.dataset_analitico.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
)
from experiments.dataset_analitico.corpus_nlu_cli import validar_lote_nlu


def test_normalizar_trecho_remove_espacos_e_pontuacao_sem_expandir() -> None:
    entrada = EntradaNLU(pergunta="Quantos casos de dengue em SP?", historico=[])
    t_sujo = Trecho(fonte="pergunta", inicio=0, fim=len(entrada.pergunta), texto=entrada.pergunta)
    norm = normalizar_trecho(entrada, t_sujo)
    assert norm.inicio == 0
    assert norm.fim == len(entrada.pergunta) - 1
    assert norm.texto == "Quantos casos de dengue em SP"
    assert not trecho_canonico(entrada, t_sujo)
    assert trecho_canonico(entrada, norm)
    assert normalizar_trecho(entrada, norm) == norm


def test_normalizar_trecho_com_espaco_inicial_e_pontuacao_dupla() -> None:
    entrada = EntradaNLU(pergunta="  dengue em RJ?! ", historico=["em 2024."])
    t = Trecho(fonte="pergunta", inicio=1, fim=len(entrada.pergunta), texto=entrada.pergunta[1:])
    norm = normalizar_trecho(entrada, t)
    assert norm.texto == "dengue em RJ"
    assert norm.inicio >= t.inicio
    assert norm.fim <= t.fim
    assert chave_canonica(entrada, t) == ("pergunta", 2, 14)

    t_hist = Trecho(fonte="historico:0", inicio=0, fim=8, texto="em 2024.")
    assert normalizar_trecho(entrada, t_hist).texto == "em 2024"


def test_validar_lote_nlu_rejeita_trecho_nao_canonico() -> None:
    entrada = EntradaNLU(pergunta="Casos de dengue?", historico=[])
    anot = AnotacaoNLU(
        versao="1.0.0",
        id="t-1",
        familia_id="fam-1",
        entrada=entrada,
        componentes=[
            ComponenteNLU(
                id="c1",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=16, texto="Casos de dengue?"),
                decisao="executar",
                depende_de=[],
            )
        ],
        esclarecimento=None,
    )
    catalogo = {"familias": [{"chave_semantica": "fam-1", "particao": "treino", "fonte": "manual"}]}
    revisoes = [{
        "id": "t-1",
        "particao": "treino",
        "revisores": [{"revisor": "r1", "papel": "revisao_cega", "acordo": True}],
        "fontes_conferidas": ["manual"],
    }]
    res = validar_lote_nlu([anot], revisoes, catalogo)
    assert any(e["id"] == "t-1" and e["motivo"] == "trecho_nao_canonico" for e in res["erros"])
