from pathlib import Path
import numpy as np
import pytest
from epidemai.openvino_reranker import OpenVinoReranker


def test_status_antes_de_carregar(tmp_path):
    reranker = OpenVinoReranker(tmp_path / "modelo")
    st = reranker.status()
    assert st["engine"] == "openvino"
    assert st["loaded"] is False
    assert st["precision"] == "int8"


def test_carregar_caminho_inexistente_lanca_filenotfound(tmp_path):
    reranker = OpenVinoReranker(tmp_path / "inexistente")
    with pytest.raises(FileNotFoundError, match="modelo OpenVINO não encontrado"):
        reranker.carregar()


def test_predict_loteia_e_retorna_array_1d(monkeypatch, tmp_path):
    modelo_dir = tmp_path / "modelo"
    modelo_dir.mkdir()
    (modelo_dir / "openvino_model_int8.xml").touch()

    class MockCompiledModel:
        def __call__(self, inputs):
            batch_len = len(inputs["input_ids"])
            return [np.array([[float(i + 1)] for i in range(batch_len)], dtype=np.float32)]

    class MockCore:
        def set_property(self, device, props): pass
        def read_model(self, xml_path): return object()
        def compile_model(self, model, device): return MockCompiledModel()

    class MockTokenizer:
        def __call__(self, queries, docs, padding=True, truncation=True, max_length=512, return_tensors="np"):
            return {
                "input_ids": np.zeros((len(queries), 10), dtype=np.int64),
                "attention_mask": np.ones((len(queries), 10), dtype=np.int64),
            }

    import openvino
    from transformers import AutoTokenizer

    monkeypatch.setattr(openvino, "Core", MockCore)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: MockTokenizer())

    reranker = OpenVinoReranker(modelo_dir, threads=4, batch_size=2)
    pares = [("p", "d1"), ("p", "d2"), ("p", "d3")]
    scores = reranker.predict(pares, batch_size=2)

    assert isinstance(scores, np.ndarray)
    assert scores.ndim == 1
    assert len(scores) == 3
    assert reranker.status()["loaded"] is True
