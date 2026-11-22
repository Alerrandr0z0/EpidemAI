"""Testes unitários do verificador documental local (ADR-007 Fase 1a)."""

from __future__ import annotations

import numpy as np

from dataset_analitico.verificador_documental_v7 import (
    _avaliar_configuracao_fase1a,
    _softmax,
    envolver_hipotese_declarativa,
    portao_ato_fala_documental,
)


def test_portao_ato_fala_e_hipotese_declarativa() -> None:
    ok_doc, mot_doc = portao_ato_fala_documental("Qual a definição de caso suspeito de SRAG no guia?")
    assert ok_doc is True
    assert mot_doc is None

    ok_q, mot_q = portao_ato_fala_documental("Quantos casos de SRAG em São Paulo em 2024?")
    assert ok_q is False
    assert mot_q == "ato_quantitativo_analitico"

    ok_op, mot_op = portao_ato_fala_documental("Como acesso ao sivep com minha senha?")
    assert ok_op is False
    assert mot_op == "ato_clinico_ou_operacional_fora_manual"

    hip = envolver_hipotese_declarativa("O que é vigilância sentinela?")
    assert hip.endswith("ao ponto: O que é vigilância sentinela.")
    probs = _softmax(np.array([[2.0, 0.0, -2.0]]))
    assert np.isclose(probs.sum(), 1.0)
    assert probs[0, 0] > probs[0, 1] > probs[0, 2]


def test_avaliar_configuracao_fase1a_calcula_wilson_95() -> None:
    casos = [
        {"id": f"nf_{i}", "estrato": "neg_facil", "texto": "Quantos óbitos por SRAG em 2024?"}
        for i in range(10)
    ] + [
        {"id": f"nd_{i}", "estrato": "neg_dificil", "texto": "Meu paciente deve ser internado?"}
        for i in range(10)
    ] + [
        {"id": f"pr_{i}", "estrato": "pos_real", "texto": "Qual a definição de caso suspeito de dengue?"}
        for i in range(5)
    ]
    scores = [[{"mod_b": 0.9, "mod_b2": 0.9, "nli": 0.9}] for _ in casos]
    res = _avaliar_configuracao_fase1a(casos, scores, usar_portao=True, lb=0.5, lb2=0.5, ln=0.5)
    assert res["neg_facil"]["fp"] == 0
    assert res["neg_dificil"]["fp"] == 0
    assert res["pos_real"]["tp"] == 5
    assert res["aprovado_teto_fp_wilson95_inf_lt_010"] is True
