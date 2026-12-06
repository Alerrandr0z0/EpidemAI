"""Testes unitários do adaptador OpenVINO opcional em `epidemai.nlu.servico`."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from epidemai.nlu.servico import _EncoderOpenVINO, _tentar_ativar_openvino


class _FakeReq:
    def __init__(self) -> None:
        self.ultima_entrada: dict[str, np.ndarray] | None = None

    def infer(self, entradas: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        self.ultima_entrada = entradas
        b, s = entradas["input_ids"].shape
        return {"last_hidden_state": np.zeros((b, s, 8), dtype=np.float32)}


class _FakeCompiled:
    def create_infer_request(self) -> _FakeReq:
        return _FakeReq()


def test_encoder_openvino_forward_retorna_tupla_tensor() -> None:
    enc = _EncoderOpenVINO(_FakeCompiled())
    ids = torch.ones((1, 4), dtype=torch.long)
    mask = torch.ones((1, 4), dtype=torch.long)
    out = enc(ids, mask)
    assert isinstance(out, tuple) and len(out) == 1
    assert out[0].shape == (1, 4, 8)
    assert enc._req.ultima_entrada is not None
    assert enc._req.ultima_entrada["input_ids"].dtype == np.int64


def test_tentar_ativar_openvino_fallback_quando_ausente(tmp_path: Path) -> None:
    orig = nn.Identity()
    modelo = SimpleNamespace(encoder=orig)
    assert _tentar_ativar_openvino(modelo, None) is False  # type: ignore[arg-type]
    assert modelo.encoder is orig
    assert _tentar_ativar_openvino(modelo, tmp_path / "inexistente.xml") is False  # type: ignore[arg-type]
    assert modelo.encoder is orig


def test_tentar_ativar_openvino_substitui_encoder_quando_valido(tmp_path: Path, monkeypatch) -> None:
    xml = tmp_path / "norberto_encoder.xml"
    xml.write_text("<net/>", encoding="utf-8")
    orig = nn.Identity()
    modelo = SimpleNamespace(encoder=orig)

    class _FakeCore:
        def compile_model(self, path: str, device: str, cfg: dict):
            assert path == str(xml)
            assert device == "CPU"
            assert cfg == {"PERFORMANCE_HINT": "LATENCY"}
            return _FakeCompiled()

    import openvino as ov

    monkeypatch.setattr(ov, "Core", _FakeCore)
    assert _tentar_ativar_openvino(modelo, xml) is True  # type: ignore[arg-type]
    assert isinstance(modelo.encoder, _EncoderOpenVINO)
