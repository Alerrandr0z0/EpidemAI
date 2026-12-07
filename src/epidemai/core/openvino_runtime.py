"""Utilitários puros de runtime OpenVINO, arena de memória e compressão INT8."""
from __future__ import annotations

from collections import Counter
import ctypes
import gc
from pathlib import Path
import sys
import threading
from typing import Any

_LOCK_CORE = threading.Lock()
_CORE_INSTANCIA: Any = None
_CORE_CLASSE: Any = None


def obter_core_openvino() -> Any:
    """Retorna singleton thread-safe de ``ov.Core()`` respeitando monkeypatches de teste."""
    global _CORE_INSTANCIA, _CORE_CLASSE
    import openvino as ov

    core_cls = ov.Core
    with _LOCK_CORE:
        if _CORE_INSTANCIA is None or _CORE_CLASSE is not core_cls:
            _CORE_INSTANCIA = core_cls()
            _CORE_CLASSE = core_cls
        return _CORE_INSTANCIA


def liberar_memoria_arena() -> None:
    """Executa ``gc.collect()`` e ``malloc_trim(0)`` (best-effort em Linux glibc)."""
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:  # noqa: BLE001
            pass


def comprimir_pesos_openvino_int8(
    src_xml: Path | str,
    dst_xml: Path | str,
    *,
    min_elems: int = 16384,
) -> dict[str, int]:
    """Comprime pesos 2D (MatMul e Gather) para INT8 por linha com dequantização pós-Gather."""
    import numpy as np
    import openvino as ov
    import openvino.opset13 as opset

    src_path = Path(src_xml)
    dst_path = Path(dst_xml)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    core = ov.Core()
    model = core.read_model(str(src_path))
    stats: Counter[str] = Counter()

    for op in list(model.get_ordered_ops()):
        if op.get_type_name() != "Constant":
            continue
        if op.get_element_type() not in (ov.Type.f16, ov.Type.f32):
            continue
        shape = list(op.get_shape())
        if len(shape) != 2 or (shape[0] * shape[1]) < min_elems:
            continue

        consumers = [inp.get_node() for inp in op.output(0).get_target_inputs()]
        target_out = op.output(0)
        if len(consumers) == 1 and consumers[0].get_type_name() == "Convert":
            conv_node = consumers[0]
            conv_consumers = [inp.get_node() for inp in conv_node.output(0).get_target_inputs()]
            gather_nodes = [c for c in conv_consumers if c.get_type_name() == "Gather"]
            is_matmul = any(c.get_type_name() == "MatMul" for c in conv_consumers)
            target_out = conv_node.output(0)
        else:
            gather_nodes = [c for c in consumers if c.get_type_name() == "Gather"]
            is_matmul = any(c.get_type_name() == "MatMul" for c in consumers)

        if not gather_nodes and not is_matmul:
            continue

        arr = op.data.astype(np.float32)
        max_abs = np.max(np.abs(arr), axis=1, keepdims=True)
        scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float16)
        q = np.clip(np.round(arr / scale.astype(np.float32)), -127, 127).astype(np.int8)

        if gather_nodes and not is_matmul:
            c_q = opset.constant(q, ov.Type.i8)
            c_scale = opset.constant(scale, ov.Type.f16)
            for gnode in gather_nodes:
                indices = gnode.input_value(1)
                axis = gnode.input_value(2)
                g_q = opset.gather(c_q, indices, axis)
                g_s = opset.gather(c_scale, indices, axis)
                deq = opset.multiply(
                    opset.convert(g_q, ov.Type.f32),
                    opset.convert(g_s, ov.Type.f32),
                )
                gnode.output(0).replace(deq.output(0))
                stats["gather_i8"] += 1
        elif is_matmul:
            c_q = opset.constant(q, ov.Type.i8)
            c_conv = opset.convert(c_q, ov.Type.f32)
            c_scale = opset.convert(opset.constant(scale, ov.Type.f16), ov.Type.f32)
            deq = opset.multiply(c_conv, c_scale)
            c_conv.get_rt_info()["precise_0"] = True
            target_out.replace(deq.output(0))
            stats["matmul_i8"] += 1

    ov.save_model(model, str(dst_path), compress_to_fp16=False)
    return dict(stats)


__all__ = [
    "comprimir_pesos_openvino_int8",
    "liberar_memoria_arena",
    "obter_core_openvino",
]
