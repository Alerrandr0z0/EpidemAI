"""Testes do suporte opcional a OpenVINO CPU no PlanejadorEncoder (GLiNER2)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from epidemai.consultas.planejador_encoder import _tentar_ativar_openvino_gliner2


def test_gliner2_openvino_retorna_false_quando_xml_ausente(tmp_path: Path) -> None:
    enc_orig = SimpleNamespace(config={"hidden_size": 768})
    modelo = SimpleNamespace(encoder=enc_orig)
    assert _tentar_ativar_openvino_gliner2(modelo, None) is False
    assert _tentar_ativar_openvino_gliner2(modelo, tmp_path / "inexistente.xml") is False
    assert modelo.encoder is enc_orig


def test_gliner2_openvino_substitui_encoder_quando_valido(tmp_path: Path, monkeypatch) -> None:
    import sys
    import numpy as np
    import torch

    xml = tmp_path / "gliner2_encoder.xml"
    xml.write_text("<net/>", encoding="utf-8")

    class _CompiledFake:
        def __call__(self, inputs):
            ids, _mask = inputs
            return [np.ones((ids.shape[0], ids.shape[1], 4), dtype=np.float32)]

    class _CoreFake:
        def compile_model(self, path, device, cfg):
            assert device == "CPU"
            assert cfg["INFERENCE_NUM_THREADS"] == 4
            return _CompiledFake()

    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(Core=_CoreFake))
    cfg_orig = SimpleNamespace(model_type="deberta-v2")
    modelo = SimpleNamespace(encoder=SimpleNamespace(config=cfg_orig))

    assert _tentar_ativar_openvino_gliner2(modelo, xml, num_threads=4) is True
    out = modelo.encoder(
        input_ids=torch.ones((1, 5), dtype=torch.long),
        attention_mask=torch.ones((1, 5), dtype=torch.long),
    )
    assert out.last_hidden_state.shape == (1, 5, 4)
    assert modelo.encoder.config is cfg_orig
