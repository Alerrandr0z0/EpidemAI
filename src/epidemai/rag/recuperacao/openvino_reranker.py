"""Wrapper do OpenVINO para inferência otimizada do Cross-Encoder na CPU."""
from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Sequence

import numpy as np

log = logging.getLogger(__name__)


class OpenVinoReranker:
    """Reranker baseado no runtime nativo C++ do OpenVINO para CPU."""

    def __init__(
        self,
        modelo_dir: Path | str,
        tokenizer_id: str = "unicamp-dl/mMiniLM-L6-v2-pt-v2",
        threads: int = 4,
        max_length: int = 512,
        batch_size: int = 20,
        latency_hint: bool = False,
        cache_dir: Path | str | None = None,
        ordenar_por_comprimento: bool = False,
    ) -> None:
        self.modelo_dir = Path(modelo_dir)
        self.tokenizer_id = tokenizer_id
        self.threads = threads
        self.max_length = max_length
        self.batch_size = batch_size
        self.latency_hint = latency_hint
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.ordenar_por_comprimento = bool(ordenar_por_comprimento)
        self._lock = threading.Lock()
        self._compiled_model = None
        self._tokenizer = None
        self._rust_tokenizer = None
        self._port_names: set[str] | None = None

    def status(self) -> dict[str, object]:
        return {
            "engine": "openvino",
            "model": self.tokenizer_id,
            "model_dir": str(self.modelo_dir),
            # O nome do XML não prova a precisão efetivamente executada.
            "precision": "unknown",
            "threads": self.threads,
            "batch_size": self.batch_size,
            "latency_hint": self.latency_hint,
            "cache_dir": str(self.cache_dir) if self.cache_dir else None,
            "loaded": self._compiled_model is not None,
        }

    def _localizar_xml(self) -> Path:
        if not self.modelo_dir.is_dir():
            raise FileNotFoundError(f"modelo OpenVINO não encontrado: diretório {self.modelo_dir} inexistente")
        prioridades = [
            self.modelo_dir / "openvino_model_int8.xml",
            self.modelo_dir / "openvino_model.xml",
        ]
        for p in prioridades:
            if p.is_file():
                return p
        candidatos = sorted(self.modelo_dir.glob("*.xml"))
        if candidatos:
            return candidatos[0]
        raise FileNotFoundError(f"modelo OpenVINO não encontrado em {self.modelo_dir} (nenhum arquivo .xml presente)")

    def carregar(self) -> None:
        if self._compiled_model is not None:
            return
        with self._lock:
            if self._compiled_model is not None:
                return
            xml_file = self._localizar_xml()
            log.info("carregando modelo OpenVINO a partir de %s", xml_file)
            from ...core.openvino_runtime import liberar_memoria_arena, obter_core_openvino

            core = obter_core_openvino()
            props: dict[str, str] = {"INFERENCE_NUM_THREADS": str(self.threads)}
            if self.latency_hint:
                props["PERFORMANCE_HINT"] = "LATENCY"
            if self.cache_dir is not None:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                props["CACHE_DIR"] = str(self.cache_dir)
            model = core.read_model(str(xml_file))
            try:
                compiled = core.compile_model(model, "CPU", props)
            except TypeError:
                if self.cache_dir is not None:
                    core.set_property({"CACHE_DIR": str(self.cache_dir)})
                core.set_property("CPU", {k: v for k, v in props.items() if k != "CACHE_DIR"})
                compiled = core.compile_model(model, "CPU")

            port_names: set[str] = set()
            if hasattr(compiled, "inputs"):
                for inp in compiled.inputs:
                    name = getattr(inp, "any_name", None)
                    if name:
                        port_names.add(name)
            self._port_names = port_names

            tok_json = self.modelo_dir / "tokenizer.json"
            if tok_json.is_file():
                from tokenizers import Tokenizer

                tok = Tokenizer.from_file(str(tok_json))
                tok.enable_truncation(max_length=self.max_length)
                pad_token = "<pad>"
                pad_id = 0
                for cand in ("<pad>", "[PAD]"):
                    cid = tok.token_to_id(cand)
                    if cid is not None:
                        pad_token = cand
                        pad_id = int(cid)
                        break
                tok.enable_padding(pad_id=pad_id, pad_token=pad_token)
                self._rust_tokenizer = tok
                self._tokenizer = None
            else:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(str(self.tokenizer_id))
                self._rust_tokenizer = None
            self._compiled_model = compiled
            liberar_memoria_arena()

    def predict(
        self,
        pares: Sequence[tuple[str, str]],
        batch_size: int | None = None,
        show_progress_bar: bool = False,
        ordenar_por_comprimento: bool | None = None,
    ) -> np.ndarray:
        if not pares:
            return np.empty(0, dtype=np.float32)
        self.carregar()

        ordenar = self.ordenar_por_comprimento if ordenar_por_comprimento is None else ordenar_por_comprimento
        if ordenar and len(pares) > 1:
            indices_ord = sorted(range(len(pares)), key=lambda idx: len(pares[idx][0]) + len(pares[idx][1]))
            pares_para_processar = [pares[i] for i in indices_ord]
        else:
            indices_ord = None
            pares_para_processar = list(pares)

        bs = batch_size or self.batch_size
        todos_scores: list[np.ndarray] = []

        for i in range(0, len(pares_para_processar), bs):
            lote = pares_para_processar[i : i + bs]
            queries = [p[0] for p in lote]
            docs = [p[1] for p in lote]
            if self._rust_tokenizer is not None:
                encs = self._rust_tokenizer.encode_batch(list(zip(queries, docs, strict=True)))
                tokens = {
                    "input_ids": np.asarray([e.ids for e in encs], dtype=np.int64),
                    "attention_mask": np.asarray([e.attention_mask for e in encs], dtype=np.int64),
                    "token_type_ids": np.asarray([e.type_ids for e in encs], dtype=np.int64),
                }
            else:
                tokens = self._tokenizer(
                    queries,
                    docs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="np",
                )
            # Filtra tensores apenas para portas declaradas no modelo compilado
            port_names = self._port_names
            if port_names is None:
                port_names = set()
                if hasattr(self._compiled_model, "inputs"):
                    for inp in self._compiled_model.inputs:
                        name = getattr(inp, "any_name", None)
                        if name:
                            port_names.add(name)
                self._port_names = port_names
            if port_names:
                inputs = {k: v for k, v in tokens.items() if k in port_names}
            else:
                inputs = {k: v for k, v in tokens.items() if k in {"input_ids", "attention_mask", "token_type_ids"}}
            outputs = self._compiled_model(inputs)
            # outputs pode ser dict com Output objects como chaves ou lista
            if isinstance(outputs, dict):
                logits = next(iter(outputs.values()))
            else:
                logits = outputs[0]
            todos_scores.append(np.asarray(logits, dtype=np.float32))

        scores_concatenados = np.concatenate(todos_scores).flatten()
        if indices_ord is not None:
            scores_reconstituidos = np.empty(len(pares), dtype=np.float32)
            for pos_ordenada, orig_idx in enumerate(indices_ord):
                scores_reconstituidos[orig_idx] = scores_concatenados[pos_ordenada]
            return scores_reconstituidos

        return scores_concatenados
