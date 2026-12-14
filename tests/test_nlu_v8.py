"""Testes unitários da Etapa 1 da v8.0 (p_gap_dropout, Mahalanobis++ nativo e OOD assimétrico)."""

from __future__ import annotations

import pytest
import torch

from epidemai.nlu.decodificacao_nlu import calcular_distancia_mahalanobis
from epidemai.nlu.modelo_nlu import ModeloNLU
from experiments.dataset_analitico.ciclo_nlu import _ajustar_mahalanobis_ood
from experiments.dataset_analitico.treinar_nlu_cli import validar_config
from tests.test_nlu_v7 import _EncV7


def test_modelo_nlu_p_gap_dropout_validacao_e_comportamento() -> None:
    with pytest.raises(ValueError, match="p_gap_dropout"):
        ModeloNLU(_EncV7(8), dimensao=8, cabecas_v7=True, versao_contrato="2.0.0", p_gap_dropout=1.0)
    with pytest.raises(ValueError, match="p_gap_dropout"):
        ModeloNLU(_EncV7(8), dimensao=8, cabecas_v7=True, versao_contrato="2.0.0", p_gap_dropout=True)  # type: ignore[arg-type]

    torch.manual_seed(7)
    m_zero = ModeloNLU(_EncV7(8), dimensao=8, cabecas_v7=True, versao_contrato="2.0.0", p_gap_dropout=0.0)
    m_drop = ModeloNLU(_EncV7(8), dimensao=8, cabecas_v7=True, versao_contrato="2.0.0", p_gap_dropout=0.5)
    m_drop.load_state_dict(m_zero.state_dict())

    estados = torch.randn((10, 8), dtype=torch.float32)
    spans = [(0, 3), (5, 9)]

    m_zero.eval()
    m_drop.eval()
    with torch.no_grad():
        out_zero_eval = m_zero.prever_spans(estados, spans)["decisoes"]
        out_drop_eval = m_drop.prever_spans(estados, spans)["decisoes"]
    assert torch.allclose(out_zero_eval, out_drop_eval, atol=1e-6)

    m_drop.train()
    torch.manual_seed(123)
    saidas_treino = [m_drop.prever_spans(estados, spans)["decisoes"].detach() for _ in range(8)]
    assert any(not torch.allclose(saidas_treino[0], s, atol=1e-6) for s in saidas_treino[1:])


def test_ajustar_mahalanobis_l2_nativo() -> None:
    from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho
    from epidemai.nlu.tokens_nlu import preparar_entrada
    from tests.test_nlu_v5_1 import TokenizerFalso

    tok = TokenizerFalso()
    exemplos = []
    for i, dec in enumerate(("executar", "clarificar", "fora_escopo", "nao_respondível", "documental")):
        ent = EntradaNLU(pergunta=f"termo{i} consulta", historico=[])
        tokens = preparar_entrada(ent, tok, limite=32, orcamento_tokens=64, data_referencia="2026-06-15")
        anot = AnotacaoNLU(
            versao="2.0.0",
            id=f"m_{i}",
            familia_id="f",
            entrada=ent,
            componentes=[
                ComponenteNLU(
                    id="c0",
                    trecho=Trecho(fonte="pergunta", inicio=0, fim=len(ent.pergunta), texto=ent.pergunta),
                    decisao=dec,
                    depende_de=[],
                )
            ],
            esclarecimento=None,
        )
        exemplos.append({"ouro": anot, "tokens": tokens})

    modelo = ModeloNLU(_EncV7(8), dimensao=8, cabecas_v7=True, versao_contrato="2.0.0")
    mah_l2 = _ajustar_mahalanobis_ood(modelo, exemplos, tamanho_lote=4, normalizar_l2=True)
    assert mah_l2 is not None
    assert mah_l2.get("normalizar_l2") is True
    normas = torch.linalg.vector_norm(mah_l2["medias"], dim=-1)
    assert torch.allclose(normas, torch.ones_like(normas), atol=1e-5)

    emb = torch.randn(8, dtype=torch.float32).numpy()
    mah_np = {k: (v.numpy() if hasattr(v, "numpy") else v) for k, v in mah_l2.items()}
    d1 = calcular_distancia_mahalanobis(emb, mah_np)
    d2 = calcular_distancia_mahalanobis(5.0 * emb, mah_np)
    assert d1 is not None and d2 is not None
    assert d1 == pytest.approx(d2, rel=1e-5)


def test_validar_config_v8_novas_chaves() -> None:
    import json
    from pathlib import Path

    cfg_base = json.loads(
        (Path(__file__).resolve().parents[1] / "experiments" / "nlu_caminho_b" / "config_cb_v7.json").read_text(
            encoding="utf-8"
        )
    )
    cfg = {
        **cfg_base,
        "p_gap_dropout": 0.30,
        "mahalanobis_normalizar_l2": True,
    }
    validar_config(cfg)
    with pytest.raises(ValueError, match="p_gap_dropout"):
        validar_config({**cfg, "p_gap_dropout": 0.9})
    with pytest.raises(ValueError, match="mahalanobis_normalizar_l2"):
        validar_config({**cfg, "mahalanobis_normalizar_l2": "sim"})
