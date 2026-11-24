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


def test_auditoria_verificador_documental_portao_cache_e_bordas(tmp_path: object, monkeypatch: object) -> None:
    import json
    from pathlib import Path
    from types import SimpleNamespace
    import pytest
    import torch

    assert isinstance(tmp_path, Path)

    from dataset_analitico.verificador_documental_v7 import (
        IndiceManuais2024,
        ParagrafoManual,
        PontuadorCrossEncoderLocal,
        PontuadorNLIOnnxLocal,
    )

    # 1. Imperativos documentais legítimos liberados e consultas quantitativas bloqueadas (Fix 2.2)
    doc_imperativos = (
        "Liste os critérios de encerramento de casos confirmados de dengue no guia em 2024.",
        "Mostre o fluxo de notificações do SINAN.",
        "Traga as recomendações de manejo clínico para dengue no guia.",
        "Exiba a definição de taxa de letalidade hospitalar segundo o manual de 2024.",
    )
    for txt in doc_imperativos:
        ok, mot = portao_ato_fala_documental(txt)
        assert ok is True, f"Falso veto documental em {txt!r}: {mot}"

    quant_proibidos = (
        "Liste os municípios com mais notificações de dengue em 2024.",
        "Mostre a taxa de letalidade hospitalar de SRAG em Alagoas.",
        "Traga os casos notificados do SINAN por UF.",
        "Calcule a incidência acumulada de dengue em 2023.",
    )
    for txt in quant_proibidos:
        ok, mot = portao_ato_fala_documental(txt)
        assert ok is False and mot == "ato_quantitativo_analitico", txt

    # 2. buscar_lote defensivo para top_k <= 0 ou acervo vazio
    ind_vazio = IndiceManuais2024([], np.zeros((0, 4), dtype=np.float32))
    assert ind_vazio.buscar_lote(["dengue"], top_k=3) == [[]]
    ind_one = IndiceManuais2024(
        [ParagrafoManual(idx=0, fonte_id="f", texto="dengue", linha_inicio=1, linha_fim=2)],
        np.ones((1, 4), dtype=np.float32),
    )
    assert ind_one.buscar_lote(["dengue"], top_k=0) == [[]]

    # 3. Cache NPZ atômico, tolerante a arquivo corrompido e sem sufixo '.npz' (Fix 1.4)
    monkeypatch.setattr(
        "dataset_analitico.verificador_documental_v7.carregar_paragrafos_acervo_2024",
        lambda _fj, _r: [{"fonte_id": "gvs", "texto": "Critério de dengue.", "linha_inicio": 1, "linha_fim": 2}],
    )
    monkeypatch.setattr(
        IndiceManuais2024,
        "codificar",
        lambda _self, textos, **_kw: np.ones((len(textos), 4), dtype=np.float32),
    )
    fontes_fake = tmp_path / "fontes.json"
    fontes_fake.write_text("{}", encoding="utf-8")
    cache_sem_ext = tmp_path / "cache_embs_custom"
    cache_sem_ext.write_bytes(b"corrupted-zip-bytes")

    with pytest.warns(UserWarning, match="cache NPZ inválido"):
        ind_rec = IndiceManuais2024.carregar_ou_construir(fontes_json=fontes_fake, cache_npz=cache_sem_ext)
    assert cache_sem_ext.is_file()
    assert not (tmp_path / "cache_embs_custom.npz").exists()
    assert ind_rec.embeddings.shape == (1, 4)

    ind_hit = IndiceManuais2024.carregar_ou_construir(fontes_json=fontes_fake, cache_npz=cache_sem_ext)
    assert ind_hit.embeddings.shape == (1, 4)

    # 4. PontuadorCrossEncoderLocal suporta 2 logits e falling back de truncation='only_second'
    ce = PontuadorCrossEncoderLocal("stub")
    ce._tokenizer = lambda a, b, **kw: {"ok": len(a)}  # type: ignore[assignment]
    ce._model = lambda **_kw: SimpleNamespace(logits=torch.tensor([[0.0, 2.0]]))  # type: ignore[assignment]
    sc2 = ce.pontuar_pares([("pergunta", "trecho")])
    assert len(sc2) == 1 and 0.85 < sc2[0] < 0.90

    # 5. PontuadorNLIOnnxLocal falha explicitamente com id2label inválido
    snap_bad = tmp_path / "snap_bad"
    snap_bad.mkdir()
    (snap_bad / "config.json").write_text(json.dumps({"id2label": {"0": "other"}}), encoding="utf-8")
    nli_bad = PontuadorNLIOnnxLocal(snapshot_dir=snap_bad)
    with pytest.raises(ValueError, match="id2label inválido"):
        nli_bad._garantir_carregado()

    # 6. _avaliar_configuracao_fase1a trata estrato vazio e rejeita estrato desconhecido
    res_vazio = _avaliar_configuracao_fase1a(
        [{"id": "p0", "estrato": "pos_real", "texto": "Definição de dengue"}],
        [[{"mod_b": 0.9, "mod_b2": 0.9, "nli": 0.9}]],
        usar_portao=True,
        lb=0.5,
        lb2=0.5,
        ln=0.5,
    )
    assert res_vazio["neg_facil"]["taxa_fp"] == 0.0
    assert res_vazio["neg_dificil"]["n"] == 0
    with pytest.raises(ValueError, match="estrato desconhecido"):
        _avaliar_configuracao_fase1a(
            [{"id": "x", "estrato": "invalido", "texto": "Teste"}],
            [[{"mod_b": 0.9, "mod_b2": 0.9, "nli": 0.9}]],
            usar_portao=True,
            lb=0.5,
            lb2=0.5,
            ln=0.5,
        )

