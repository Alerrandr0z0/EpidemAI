import pytest

from experiments import reranker_backends as backends


def test_pytorch_does_not_export(tmp_path, monkeypatch):
    monkeypatch.setattr(backends, "_exportar", lambda *a: pytest.fail("unexpected export"))
    assert backends.preparar("pytorch-fp32", "model", tmp_path)["available"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("variant", ["onnx-fp32", "onnx-int8", "openvino-fp32", "openvino-int8"])
def test_successful_export_becomes_loadable(tmp_path, monkeypatch, variant):
    def export(v, model, target):
        target.mkdir(parents=True)
        (target / "data").write_text(v)
    monkeypatch.setattr(backends, "_exportar", export)
    result = backends.preparar(variant, "model", tmp_path)
    assert result["available"]
    assert (tmp_path / variant / "data").read_text() == variant


def test_failed_export_is_not_loadable(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("conversion failed")
    monkeypatch.setattr(backends, "_exportar", fail)
    result = backends.preparar("onnx-int8", "model", tmp_path)
    assert not result["available"] and "conversion failed" in result["reason"]
    with pytest.raises((ValueError, FileNotFoundError)):
        backends.criar("onnx-int8", "model", tmp_path / "onnx-int8", 512)


def test_unknown_variant_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        backends.preparar("unknown", "model", tmp_path)


def test_onnx_usa_quatro_threads_e_arquivo_int8(tmp_path, monkeypatch):
    import json
    import sentence_transformers
    artifact = tmp_path / "int8"
    (artifact / "onnx").mkdir(parents=True)
    (artifact / "onnx" / "model_int8.onnx").touch()
    (artifact / "benchmark-metadata.json").write_text(json.dumps({"model": "model", "variant": "onnx-int8"}))
    captured = {}
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", lambda *a, **kw: captured.update(kw) or object())
    backends.criar("onnx-int8", "model", artifact, 512)
    assert captured["model_kwargs"]["session_options"].intra_op_num_threads == 4
    assert captured["model_kwargs"]["file_name"] == "onnx/model_int8.onnx"


@pytest.mark.parametrize("variant,ext,expected_threads,expected_file", [
    ("onnx-fp32", "onnx", 4, None),
    ("openvino-fp32", "xml", None, None),
    ("openvino-int8", "xml", None, "openvino/openvino_model_int8.xml"),
])
def test_criar_configura_kwargs_corretamente(tmp_path, monkeypatch, variant, ext, expected_threads, expected_file):
    import json
    import sentence_transformers
    artifact = tmp_path / variant
    backend = variant.split("-")[0]
    sub = artifact / backend
    sub.mkdir(parents=True)
    if "int8" in variant:
        (sub / f"{backend}_model_int8.{ext}").touch()
    else:
        (sub / f"{backend}_model.{ext}").touch()
    (artifact / "benchmark-metadata.json").write_text(json.dumps({"model": "model", "variant": variant}))
    captured = {}
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", lambda *a, **kw: captured.update(kw) or object())
    backends.criar(variant, "model", artifact, 512)
    kw = captured["model_kwargs"]
    if backend == "onnx":
        assert kw["session_options"].intra_op_num_threads == expected_threads
    else:
        assert kw["ov_config"] == {"INFERENCE_NUM_THREADS": "4"}
    if expected_file:
        assert kw["file_name"] == expected_file

