"""Wrapper OpenVINO CPU zero-torch para modelos de embeddings."""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
import logging
from pathlib import Path
import threading
from typing import Any

import numpy as np

from .openvino_runtime import liberar_memoria_arena, obter_core_openvino

log = logging.getLogger(__name__)


def _sha256_arquivos(*caminhos: Path) -> str:
    digest = hashlib.sha256()
    for caminho in caminhos:
        with caminho.open("rb") as arquivo:
            for bloco in iter(lambda: arquivo.read(1024 * 1024), b""):
                digest.update(bloco)
    return digest.hexdigest()


class OpenVinoEmbedder:
    """Executor de embeddings via OpenVINO + ``tokenizers`` sem importar ``torch``."""

    def __init__(
        self,
        modelo_dir: Path | str,
        *,
        max_length: int = 768,
        threads: int = 4,
        batch_size: int = 32,
    ) -> None:
        self.modelo_dir = Path(modelo_dir)
        self.max_length = int(max_length)
        self.threads = int(threads)
        self.batch_size = int(batch_size)
        self._lock = threading.Lock()
        self._compiled_model: Any = None
        self._tokenizer: Any = None
        self._manifesto_cache: dict[str, str] | None = None
        self.prompts: dict[str, str] = self._carregar_prompts()

    def _carregar_prompts(self) -> dict[str, str]:
        p = self.modelo_dir / "config_prompts.json"
        if not p.is_file():
            return {}
        try:
            dados = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {str(k): str(v) for k, v in dados.items()} if isinstance(dados, dict) else {}

    def _localizar_xml(self) -> Path:
        if not self.modelo_dir.is_dir():
            raise FileNotFoundError(f"diretório OpenVINO inexistente: {self.modelo_dir}")
        for nome in ("bekko_int8.xml", "bekko_fp16.xml", "openvino_model_int8.xml", "openvino_model.xml"):
            cand = self.modelo_dir / nome
            if cand.is_file():
                return cand
        candidatos = sorted(self.modelo_dir.glob("*.xml"))
        if not candidatos:
            raise FileNotFoundError(f"nenhum .xml OpenVINO em {self.modelo_dir}")
        return candidatos[0]

    def _carregar(self) -> None:
        if self._compiled_model is not None and self._tokenizer is not None:
            return
        with self._lock:
            if self._compiled_model is not None and self._tokenizer is not None:
                return
            from tokenizers import Tokenizer

            xml_path = self._localizar_xml()
            tok_path = self.modelo_dir / "tokenizer.json"
            if not tok_path.is_file():
                raise FileNotFoundError(f"tokenizer.json ausente em {self.modelo_dir}")

            tok = Tokenizer.from_file(str(tok_path))
            tok.enable_truncation(max_length=self.max_length)
            pad_token = "[PAD]"
            pad_id = 0
            if hasattr(tok, "token_to_id"):
                for cand in ("[PAD]", "<pad>"):
                    cid = tok.token_to_id(cand)
                    if cid is not None:
                        pad_token = cand
                        pad_id = int(cid)
                        break
            tok.enable_padding(pad_id=pad_id, pad_token=pad_token)
            liberar_memoria_arena()

            core = obter_core_openvino()
            compiled = core.compile_model(
                str(xml_path),
                "CPU",
                {
                    "PERFORMANCE_HINT": "LATENCY",
                    "INFERENCE_NUM_THREADS": self.threads,
                },
            )
            liberar_memoria_arena()
            self._tokenizer = tok
            self._compiled_model = compiled

    def metadados_manifesto(self) -> dict[str, str]:
        """Metadados criptográficos dos artefatos OpenVINO para invalidação segura de cache."""
        if self._manifesto_cache is not None:
            return dict(self._manifesto_cache)
        xml_path = self._localizar_xml()
        arqs_modelo = [arq for arq in (xml_path, xml_path.with_suffix(".bin")) if arq.is_file()]
        tok_path = self.modelo_dir / "tokenizer.json"
        tok_rev = _sha256_arquivos(tok_path) if tok_path.is_file() else "unknown"
        self._manifesto_cache = {
            "embedding_revision": _sha256_arquivos(*arqs_modelo),
            "tokenizer_name": self.modelo_dir.name,
            "tokenizer_class": "OpenVinoEmbedder",
            "tokenizer_revision": tok_rev,
        }
        return dict(self._manifesto_cache)

    def status(self) -> dict[str, object]:
        return {
            "engine": "openvino",
            "model_dir": str(self.modelo_dir),
            "max_length": self.max_length,
            "threads": self.threads,
            "batch_size": self.batch_size,
            "loaded": self._compiled_model is not None,
        }

    def encode(
        self,
        sentences: str | Sequence[str],
        *,
        batch_size: int | None = None,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        prompt_name: str | None = None,
    ) -> np.ndarray:
        """Codifica textos em matriz ``float32`` compatível com ``SentenceTransformer.encode``."""
        _ = show_progress_bar
        unico = isinstance(sentences, str)
        prefixo = self.prompts.get(prompt_name, "") if prompt_name else ""
        textos = [sentences] if unico else list(sentences)
        if prefixo:
            textos = [prefixo + t for t in textos]
        if not textos:
            return np.empty((0, 0), dtype=np.float32)

        cache_key = (textos[0], bool(normalize_embeddings)) if (len(textos) == 1 and prompt_name == "query") else None
        if cache_key is not None:
            qcache = getattr(self, "_query_cache", None)
            if qcache is not None and cache_key in qcache:
                qcache.move_to_end(cache_key)
                cached = qcache[cache_key]
                return cached[0].copy() if unico else cached.copy()

        self._carregar()
        bs = max(1, int(batch_size or self.batch_size))
        blocos: list[np.ndarray] = []
        for i in range(0, len(textos), bs):
            lote = textos[i : i + bs]
            encs = self._tokenizer.encode_batch(lote)
            ids = np.asarray([e.ids for e in encs], dtype=np.int64)
            mask = np.asarray([e.attention_mask for e in encs], dtype=np.int64)
            out = np.asarray(self._compiled_model([ids, mask])[0], dtype=np.float32)
            if normalize_embeddings and out.size:
                normas = np.linalg.norm(out, axis=-1, keepdims=True)
                out = out / np.maximum(normas, 1e-12)
            blocos.append(out)
        mat = np.concatenate(blocos, axis=0) if len(blocos) > 1 else blocos[0]
        if cache_key is not None:
            from collections import OrderedDict

            qcache = getattr(self, "_query_cache", None)
            if qcache is None:
                qcache = OrderedDict()
                self._query_cache = qcache
            qcache[cache_key] = mat.copy()
            qcache.move_to_end(cache_key)
            while len(qcache) > 32:
                qcache.popitem(last=False)
        return mat[0] if unico else mat


__all__ = ["OpenVinoEmbedder"]
