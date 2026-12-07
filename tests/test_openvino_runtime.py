"""Testes unitários para ``epidemai.core.openvino_runtime`` e seleção de XML INT8."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def test_obter_core_openvino_singleton_e_respeita_monkeypatch(monkeypatch) -> None:
    from epidemai.core import openvino_runtime as rt

    class _CoreA:
        pass

    class _CoreB:
        pass

    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(Core=_CoreA))
    c1 = rt.obter_core_openvino()
    c2 = rt.obter_core_openvino()
    assert isinstance(c1, _CoreA)
    assert c1 is c2

    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(Core=_CoreB))
    c3 = rt.obter_core_openvino()
    assert isinstance(c3, _CoreB)
    assert c3 is not c1


def test_liberar_memoria_arena_nao_falha() -> None:
    from epidemai.core.openvino_runtime import liberar_memoria_arena

    liberar_memoria_arena()


def test_comprimir_pesos_openvino_int8_matmul_e_gather(tmp_path: Path) -> None:
    import openvino as ov
    import openvino.opset13 as opset

    from epidemai.core.openvino_runtime import comprimir_pesos_openvino_int8

    rng = np.random.default_rng(7)
    emb = rng.normal(0.0, 0.5, size=(512, 64)).astype(np.float32)
    w = rng.normal(0.0, 0.2, size=(64, 64)).astype(np.float32)

    inp_ids = opset.parameter([1, 8], ov.Type.i64, name="input_ids")
    g = opset.gather(
        opset.constant(emb, ov.Type.f32),
        inp_ids,
        opset.constant(np.array(0, dtype=np.int64)),
    )
    mm = opset.matmul(g, opset.constant(w, ov.Type.f32), False, True)
    model = ov.Model([mm], [inp_ids], "tiny_ir")

    src_xml = tmp_path / "tiny_fp16.xml"
    dst_xml = tmp_path / "tiny_int8.xml"
    ov.save_model(model, str(src_xml), compress_to_fp16=True)

    stats = comprimir_pesos_openvino_int8(src_xml, dst_xml, min_elems=1024)
    assert stats == {"gather_i8": 1, "matmul_i8": 1}
    assert dst_xml.with_suffix(".bin").stat().st_size < src_xml.with_suffix(".bin").stat().st_size

    core = ov.Core()
    cm_fp16 = core.compile_model(str(src_xml), "CPU")
    cm_int8 = core.compile_model(str(dst_xml), "CPU")
    sample = np.array([[1, 5, 17, 42, 99, 128, 255, 500]], dtype=np.int64)
    out_fp16 = next(iter(cm_fp16([sample]).values())).reshape(-1).astype(np.float64)
    out_int8 = next(iter(cm_int8([sample]).values())).reshape(-1).astype(np.float64)
    cos = float(np.dot(out_fp16, out_int8) / (np.linalg.norm(out_fp16) * np.linalg.norm(out_int8)))
    assert cos > 0.995


def test_openvino_embedder_prefere_bekko_int8_xml(tmp_path: Path) -> None:
    from epidemai.rag.recuperacao.openvino_embedder import OpenVinoEmbedder

    (tmp_path / "bekko_fp16.xml").write_text("<net/>", encoding="utf-8")
    (tmp_path / "bekko_int8.xml").write_text("<net/>", encoding="utf-8")

    emb = OpenVinoEmbedder(tmp_path)
    assert emb._localizar_xml().name == "bekko_int8.xml"
