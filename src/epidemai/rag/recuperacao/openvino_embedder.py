"""Wrapper OpenVINO CPU zero-torch para modelos de embeddings (ex.: Bekko)."""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
import logging
from pathlib import Path
import threading
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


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

            from ...core.openvino_runtime import liberar_memoria_arena, obter_core_openvino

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
        h_modelo = hashlib.sha256()
        for arq in (xml_path, xml_path.with_suffix(".bin")):
            if arq.is_file():
                with arq.open("rb") as f:
                    for bloco in iter(lambda: f.read(1024 * 1024), b""):
                        h_modelo.update(bloco)
        tok_path = self.modelo_dir / "tokenizer.json"
        if tok_path.is_file():
            h_tok = hashlib.sha256()
            with tok_path.open("rb") as f:
                for bloco in iter(lambda: f.read(1024 * 1024), b""):
                    h_tok.update(bloco)
            tok_rev = h_tok.hexdigest()
        else:
            tok_rev = "unknown"
        self._manifesto_cache = {
            "embedding_revision": h_modelo.hexdigest(),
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
        return mat[0] if unico else mat


def exportar_embedder_openvino(
    modelo_id: str,
    destino: Path | str,
    *,
    max_length: int = 768,
    trim_vocab: bool = False,
    quantizar_int8: bool = False,
    vocab_alvo: int | None = None,
    frequencias: dict[int, int] | None = None,
) -> Path:
    """Exporta um encoder HuggingFace com mean pooling + L2 para OpenVINO FP16."""
    import hashlib
    import json
    import openvino as ov
    import torch
    from transformers import AutoModel, AutoTokenizer

    out_dir = Path(destino)
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / "bekko_fp16.xml"

    tok = AutoTokenizer.from_pretrained(modelo_id, local_files_only=True)
    tok.save_pretrained(str(out_dir))
    modelo = AutoModel.from_pretrained(modelo_id, local_files_only=True)
    modelo.eval()

    info_trim: dict[str, Any] | None = None
    if trim_vocab:
        from epidemai.core.vocab_trim import podar_tokenizer_bpe_json

        tj_orig = json.loads(tok._tokenizer.to_str())
        res = podar_tokenizer_bpe_json(
            tj_orig, vocab_alvo=vocab_alvo, frequencias=frequencias
        )
        (out_dir / "tokenizer.json").write_text(
            json.dumps(res.tokenizer_json, ensure_ascii=False), encoding="utf-8"
        )
        orig_emb = (
            modelo.get_input_embeddings()
            if hasattr(modelo, "get_input_embeddings")
            else modelo.embeddings.tok_embeddings
        )
        orig_w = orig_emb.weight.detach()
        novo_emb = torch.nn.Embedding(
            res.vocab_podado,
            orig_w.shape[1],
            padding_idx=getattr(orig_emb, "padding_idx", None),
        )
        with torch.no_grad():
            novo_emb.weight.copy_(orig_w[list(res.kept_old_ids)])
        if hasattr(modelo, "set_input_embeddings"):
            modelo.set_input_embeddings(novo_emb)
        else:
            modelo.embeddings.tok_embeddings = novo_emb
        info_trim = {
            "modelo_id": modelo_id,
            "vocab_original": res.vocab_original,
            "vocab_podado": res.vocab_podado,
            "taxa_poda_pct": round(100.0 * (1.0 - res.vocab_podado / res.vocab_original), 2),
        }

    class _Pooler(torch.nn.Module):
        def __init__(self, enc: Any) -> None:
            super().__init__()
            self.enc = enc

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            return torch.nn.functional.normalize(pooled, p=2, dim=-1)

    _ = max_length
    dummy_ids = torch.ones((1, 32), dtype=torch.long)
    dummy_mask = torch.ones((1, 32), dtype=torch.long)
    ov_model = ov.convert_model(_Pooler(modelo), example_input=(dummy_ids, dummy_mask))
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=True)

    if quantizar_int8:
        from ...core.openvino_runtime import comprimir_pesos_openvino_int8

        xml_int8 = out_dir / "bekko_int8.xml"
        comprimir_pesos_openvino_int8(xml_path, xml_int8)
        xml_path = xml_int8

    if info_trim is not None:
        bin_path = xml_path.with_suffix(".bin")
        info_trim["quantizado_int8"] = bool(quantizar_int8)
        info_trim["bin_bytes"] = bin_path.stat().st_size
        info_trim["bin_sha256"] = hashlib.sha256(bin_path.read_bytes()).hexdigest()
        (out_dir / "manifesto_trim.json").write_text(
            json.dumps(info_trim, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return xml_path


__all__ = ["OpenVinoEmbedder", "exportar_embedder_openvino"]
