"""Testes unitários offline para o Scope-Faithfulness Gate (Etapa 1)."""

from __future__ import annotations

from experiments.nlu_caminho_b.catalogos import obter_catalogo
from experiments.nlu_caminho_b.escopo_prototipo import (
    SpanExtraido,
    avaliar_escopo_e_planejar,
    rotulos_para_operacao,
)


def _avaliar(pergunta: str, spans_slots: list[SpanExtraido], spans_shadow: list[SpanExtraido], cat_id: str = "cat_srag_minimo"):
    cat = obter_catalogo(cat_id)
    op = cat.operacoes[0] if cat_id == "cat_srag_minimo" else cat.operacoes[3]
    _, mapa = rotulos_para_operacao(op)
    return avaliar_escopo_e_planejar(pergunta, cat, op, spans_slots, spans_shadow, mapa)


def test_filtro_extra_bloqueado() -> None:
    perg = "Quantas notificações de SRAG de mulheres foram registradas em 2024?"
    dec = _avaliar(
        perg,
        [SpanExtraido("2024", "ano (quatro dígitos, ex: 2024)", perg.index("2024"), perg.index("2024") + 4, 0.9)],
        [SpanExtraido("mulheres", "filtro demográfico ou sexo ou idade", perg.index("mulheres"), perg.index("mulheres") + 8, 0.8)],
    )
    assert dec.rota == "NAO_RESPONDIVEL"
    assert dec.motivo == "unsupported_by_catalog"


def test_negacao_sem_uti_e_fora_mossoro_bloqueados() -> None:
    p1 = "Quantas notificações de SRAG sem internação em UTI ocorreram em 2024?"
    d1 = _avaliar(p1, [SpanExtraido("2024", "ano (quatro dígitos, ex: 2024)", p1.index("2024"), p1.index("2024") + 4, 0.9)], [])
    assert d1.rota == "NAO_RESPONDIVEL"

    p2 = "Quero saber as notificações de 2023 fora do município de Mossoró."
    d2 = _avaliar(
        p2,
        [SpanExtraido("2023", "ano (quatro dígitos, ex: 2024)", p2.index("2023"), p2.index("2023") + 4, 0.9)],
        [SpanExtraido("Mossoró", "localidade, estado, município ou bairro", p2.index("Mossoró"), p2.index("Mossoró") + 7, 0.9)],
    )
    assert d2.rota == "NAO_RESPONDIVEL"


def test_metrica_derivada_e_multiplicidade_bloqueadas() -> None:
    p1 = "Qual foi a taxa de letalidade das notificações de SRAG em 2024?"
    d1 = _avaliar(p1, [SpanExtraido("2024", "ano (quatro dígitos, ex: 2024)", p1.index("2024"), p1.index("2024") + 4, 0.9)], [])
    assert d1.rota == "NAO_RESPONDIVEL"

    p2 = "Compare o total de notificações de SRAG entre 2023 e 2024."
    d2 = _avaliar(p2, [SpanExtraido("2023", "ano (quatro dígitos, ex: 2024)", p2.index("2023"), p2.index("2023") + 4, 0.9)], [])
    assert d2.rota == "NAO_RESPONDIVEL"


def test_mencao_positiva_ao_escopo_fixo_aprovada() -> None:
    perg = "Quantas notificações de SRAG ocorreram em Mossoró no ano epidemiológico 2024?"
    dec = _avaliar(
        perg,
        [SpanExtraido("2024", "ano (quatro dígitos, ex: 2024)", perg.index("2024"), perg.index("2024") + 4, 0.95)],
        [SpanExtraido("Mossoró", "localidade, estado, município ou bairro", perg.index("Mossoró"), perg.index("Mossoró") + 7, 0.9)],
    )
    assert dec.rota == "CONFIRMAR"
    assert dec.argumentos == {"ano": 2024}


def test_ausencia_de_parametro_e_booleano_ambiguo_clarificam() -> None:
    d1 = _avaliar("Quantas notificações de SRAG foram registradas?", [], [])
    assert d1.rota == "CLARIFICAR"

    p2 = "Quantos boletins de surto de sarampo existem?"
    d2 = _avaliar(
        p2,
        [SpanExtraido("sarampo", "nome do agravo ou doença", p2.index("sarampo"), p2.index("sarampo") + 7, 0.9)],
        [],
        cat_id="cat_multi_vigilancia",
    )
    assert d2.rota == "CLARIFICAR"
