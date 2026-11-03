"""Wrapper do OpenVINO para inferência otimizada do Cross-Encoder na CPU."""
from __future__ import annotations

import logging
from pathlib import Path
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
    ) -> None:
        self.modelo_dir = Path(modelo_dir)
        self.tokenizer_id = tokenizer_id
        self.threads = threads
        self.max_length = max_length
        self.batch_size = batch_size
        self._compiled_model = None
        self._tokenizer = None

    def status(self) -> dict[str, object]:
        return {
            "engine": "openvino",
            "model": self.tokenizer_id,
            "model_dir": str(self.modelo_dir),
            "precision": "int8",
            "threads": self.threads,
            "batch_size": self.batch_size,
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
        xml_file = self._localizar_xml()
        log.info("carregando modelo OpenVINO a partir de %s", xml_file)
        import openvino as ov
        from transformers import AutoTokenizer

        core = ov.Core()
        core.set_property("CPU", {"INFERENCE_NUM_THREADS": str(self.threads)})
        model = core.read_model(str(xml_file))
        self._compiled_model = core.compile_model(model, "CPU")

        tok_dir = self.modelo_dir if (self.modelo_dir / "tokenizer.json").is_file() else self.tokenizer_id
        self._tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))

    def predict(
        self,
        pares: Sequence[tuple[str, str]],
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if not pares:
            return np.empty(0, dtype=np.float32)
        self.carregar()
        bs = batch_size or self.batch_size
        todos_scores: list[np.ndarray] = []

        for i in range(0, len(pares), bs):
            lote = pares[i : i + bs]
            queries = [p[0] for p in lote]
            docs = [p[1] for p in lote]
            tokens = self._tokenizer(
                queries,
                docs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            # Filtra tensores apenas para portas declaradas no modelo compilado
            port_names = set()
            if hasattr(self._compiled_model, "inputs"):
                for inp in self._compiled_model.inputs:
                    name = getattr(inp, "any_name", None)
                    if name:
                        port_names.add(name)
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

        return np.concatenate(todos_scores).flatten()
