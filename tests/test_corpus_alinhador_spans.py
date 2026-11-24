"""Testes unitários do alinhador determinístico inline ``[[cN|...]]`` (ADR-007 Fase 1)."""

from __future__ import annotations

import unicodedata

from dataset_analitico.corpus.alinhador_spans import (
    MotivoRejeicaoAlinhador,
    SpecComponenteBlueprint,
    alinhar_marcadores_inline,
    resumir_telemetria_alinhador,
)


def test_alinhador_multicomponente_acentos_e_historico_anaf() -> None:
    # Emoji + accents verify exact Python str code point offsets (UTF-32 / code points != UTF-16)
    res_emoji = alinhar_marcadores_inline(
        item_id="ex_1",
        familia_id="fam_1",
        pergunta_marcada="Olá 😊 [[c0|quantos óbitos por SRAG em São Paulo em 2024]] e [[c1|o que diz o guia sobre definição de caso]]?",
        especificacoes=[
            SpecComponenteBlueprint("c0", "executar"),
            SpecComponenteBlueprint("c1", "documental", ("c0",)),
        ],
    )
    assert res_emoji.aprovado is True
    assert res_emoji.anotacao is not None
    p = res_emoji.anotacao.entrada.pergunta
    c0, c1 = res_emoji.anotacao.componentes
    assert p[c0.trecho.inicio : c0.trecho.fim] == c0.trecho.texto
    assert p[c1.trecho.inicio : c1.trecho.fim] == c1.trecho.texto
    assert c0.trecho.texto == "quantos óbitos por SRAG em São Paulo em 2024"
    assert c1.depende_de == ["c0"]

    # Anaphoric multi-turn context in historico + multi-component spans anchored in pergunta (v2.0.0 invariant)
    res_hist = alinhar_marcadores_inline(
        item_id="ex_2",
        familia_id="fam_2",
        historico_marcado=["Quero dados de casos de SRAG em Minas Gerais em 2024."],
        pergunta_marcada="Agora filtre [[c0|esse grupo por faixa etária de idosos]] e [[c1|calcule a taxa sobre o total]].",
        especificacoes=[
            SpecComponenteBlueprint("c0", "executar", fonte_esperada="pergunta"),
            SpecComponenteBlueprint("c1", "executar", ("c0",), fonte_esperada="pergunta"),
        ],
    )
    assert res_hist.aprovado is True
    assert res_hist.anotacao is not None
    assert res_hist.anotacao.entrada.historico == ["Quero dados de casos de SRAG em Minas Gerais em 2024."]
    assert res_hist.anotacao.componentes[0].trecho.fonte == "pergunta"
    assert res_hist.anotacao.componentes[1].depende_de == ["c0"]


def test_alinhador_global_e_rejeicoes_tipadas() -> None:
    res_global = alinhar_marcadores_inline(
        item_id="glob_1",
        familia_id="fam_glob_1",
        pergunta_marcada="Qual o total?",
        especificacoes=[],
        esclarecimento="Falta especificar o indicador e o período.",
    )
    assert res_global.aprovado is True
    assert res_global.anotacao is not None
    assert res_global.anotacao.componentes == []

    rejeicoes = [
        alinhar_marcadores_inline(
            item_id="r_nfd",
            familia_id="f",
            pergunta_marcada=unicodedata.normalize("NFD", "[[c0|Óbitos em São Paulo]]?"),
            especificacoes=[SpecComponenteBlueprint("c0", "executar")],
        ),
        alinhar_marcadores_inline(
            item_id="r_mal",
            familia_id="f",
            pergunta_marcada="[[c0|Óbitos em São Paulo?",
            especificacoes=[SpecComponenteBlueprint("c0", "executar")],
        ),
        alinhar_marcadores_inline(
            item_id="r_vazio",
            familia_id="f",
            pergunta_marcada="Pergunta sem marcador nenhum?",
            especificacoes=[SpecComponenteBlueprint("c0", "executar")],
        ),
        alinhar_marcadores_inline(
            item_id="r_pont",
            familia_id="f",
            pergunta_marcada="[[c0|Qual a taxa de SRAG?]]",
            especificacoes=[SpecComponenteBlueprint("c0", "executar")],
        ),
        alinhar_marcadores_inline(
            item_id="r_dep",
            familia_id="f",
            pergunta_marcada="[[c0|Parte um]] e [[c1|parte dois]]?",
            especificacoes=[
                SpecComponenteBlueprint("c0", "executar", ("c1",)),
                SpecComponenteBlueprint("c1", "clarificar", ("c0",)),
            ],
        ),
        alinhar_marcadores_inline(
            item_id="r_dec",
            familia_id="f",
            pergunta_marcada="[[c0|Parte um]]?",
            especificacoes=[SpecComponenteBlueprint("c0", "inexistente")],
        ),
    ]
    motivos = [r.motivo_rejeicao for r in rejeicoes]
    assert motivos == [
        MotivoRejeicaoAlinhador.NORMALIZACAO_NFC_INVALIDA,
        MotivoRejeicaoAlinhador.MARCADOR_MALFORMADO,
        MotivoRejeicaoAlinhador.SPAN_VAZIO,
        MotivoRejeicaoAlinhador.FRONTEIRA_NAO_SANEADA,
        MotivoRejeicaoAlinhador.DEPENDENCIA_INVALIDA,
        MotivoRejeicaoAlinhador.DECISAO_INVALIDA,
    ]
    telemetria = resumir_telemetria_alinhador([*rejeicoes])
    assert telemetria["total"] == 6
    assert telemetria["aprovados"] == 0
    assert telemetria["taxa_rejeicao"] == 1.0
