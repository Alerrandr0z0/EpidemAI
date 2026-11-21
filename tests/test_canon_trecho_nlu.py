"""Testes de canonização de bordas de spans NLU."""

from __future__ import annotations

from epidemai.nlu.canon_trecho_nlu import (
    _sanear_regra_preambulo,
    chave_canonica,
    normalizar_trecho,
    trecho_canonico,
    trecho_saneado_v6,
)
from epidemai.nlu.contrato_nlu_unificado import (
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


def test_sanear_regra_preambulo_e_trecho_saneado_v6() -> None:
    pergunta = "Olá, por gentileza, quantos casos em 2024?"
    entrada = EntradaNLU(pergunta=pergunta, historico=[])
    bruto = Trecho(fonte="pergunta", inicio=0, fim=len(pergunta) - 1, texto=pergunta[:-1])
    saneado = _sanear_regra_preambulo(entrada, bruto, prev_fim=0)
    assert saneado.texto == "quantos casos em 2024"
    assert not trecho_saneado_v6(entrada, bruto, prev_fim=0)
    assert trecho_saneado_v6(entrada, saneado, prev_fim=0)

    # Não remove preâmbulo se o trecho não começa no início ou já há trecho anterior
    assert _sanear_regra_preambulo(entrada, bruto, prev_fim=5) == bruto
    so_saudacao = EntradaNLU(pergunta="Olá!", historico=[])
    t_ola = Trecho(fonte="pergunta", inicio=0, fim=3, texto="Olá")
    assert _sanear_regra_preambulo(so_saudacao, t_ola, prev_fim=0) == t_ola

    # Ponte não saneada também falha trecho_saneado_v6
    p_ponte = EntradaNLU(pergunta="Casos em SP e com base nisso, calcule a media", historico=[])
    i_p = p_ponte.pergunta.index("com base nisso")
    t_ponte = Trecho(fonte="pergunta", inicio=i_p, fim=len(p_ponte.pergunta), texto=p_ponte.pergunta[i_p:])
    assert trecho_canonico(p_ponte, t_ponte)
    assert not trecho_saneado_v6(p_ponte, t_ponte, prev_fim=12)
