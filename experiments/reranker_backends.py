"""Preparação isolada de variantes experimentais do cross-encoder."""
from __future__ import annotations

import json
import os
from pathlib import Path

VARIANTES = {"pytorch-fp32", "onnx-fp32", "onnx-int8", "openvino-fp32", "openvino-int8"}


def _validar(variante: str) -> None:
    if variante not in VARIANTES:
        raise ValueError(f"variante desconhecida: {variante}")


def _exportar(variante: str, modelo: str, destino: Path) -> None:
    from sentence_transformers import CrossEncoder

    backend, precisao = variante.split("-")
    destino.mkdir(parents=True, exist_ok=False)
    motor = CrossEncoder(modelo, backend=backend, model_kwargs={"export": True}, max_length=512)
    motor.save_pretrained(str(destino), create_model_card=False)
    if precisao == "int8":
        if backend == "onnx":
            from sentence_transformers.backend import export_dynamic_quantized_onnx_model
            export_dynamic_quantized_onnx_model(motor, "avx2", str(destino), file_suffix="int8")
        else:
            from sentence_transformers.backend import export_static_quantized_openvino_model
            export_static_quantized_openvino_model(motor, None, str(destino), file_suffix="int8")


def preparar(variante: str, modelo: str, destino: Path) -> dict:
    _validar(variante)
    if variante == "pytorch-fp32":
        return {"available": True, "variant": variante, "artifact": None}
    alvo = destino / variante
    try:
        if alvo.exists():
            raise FileExistsError(f"artefato já existe: {alvo}")
        _exportar(variante, modelo, alvo)
        metadata = {"variant": variante, "model": modelo}
        marker = alvo / "benchmark-metadata.json"
        marker.write_text(json.dumps(metadata), encoding="utf-8")
        return {"available": True, "variant": variante, "artifact": os.fspath(alvo)}
    except Exception as exc:
        return {"available": False, "variant": variante, "reason": f"{type(exc).__name__}: {exc}"}


def criar(variante: str, modelo: str, artefato: Path, max_length: int) -> object:
    _validar(variante)
    from sentence_transformers import CrossEncoder

    if variante == "pytorch-fp32":
        return CrossEncoder(modelo, max_length=max_length, model_kwargs={"dtype": "float32"})
    meta = json.loads((artefato / "benchmark-metadata.json").read_text(encoding="utf-8"))
    if meta != {"variant": variante, "model": modelo}:
        raise ValueError("metadados do artefato não correspondem à variante")
    backend, precisao = variante.split("-")
    kwargs = {}
    if backend == "onnx":
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        kwargs["session_options"] = options
    elif backend == "openvino":
        kwargs["ov_config"] = {"INFERENCE_NUM_THREADS": "4"}
    if precisao == "int8":
        extensao = "onnx" if backend == "onnx" else "xml"
        arquivos = sorted(artefato.rglob(f"*int8*.{extensao}"))
        if len(arquivos) != 1:
            raise ValueError(f"esperado exatamente um artefato INT8, encontrados {len(arquivos)}")
        kwargs["file_name"] = str(arquivos[0].relative_to(artefato))
    return CrossEncoder(str(artefato), backend=backend, max_length=max_length, model_kwargs=kwargs)
