"""Extrator zero-torch para GLiNER2 (``SpanMarkerV0`` + ``CountLSTM`` t=0) sobre OpenVINO."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, cast
import unicodedata

import numpy as np

from ..core.openvino_runtime import liberar_memoria_arena, obter_core_openvino
from .escopo import SpanExtraido

_MARCAS_UNICOD = "".join(
    chr(c) for c in range(0x110000) if unicodedata.category(chr(c)).startswith("M")
)
_WORD_CLASS = rf"[\w{_MARCAS_UNICOD}\u200c\u200d]"
_REGEX_PALAVRAS = re.compile(
    rf"""(?:https?://[^\s]+|www\.[^\s]+)
    |[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{{2,}}
    |@[a-z0-9_]+
    |{_WORD_CLASS}+(?:[-_]{_WORD_CLASS}+)*
    |\S""",
    re.VERBOSE | re.IGNORECASE,
)


def _dividir_palavras(texto: str) -> list[tuple[str, int, int]]:
    return [(m.group().lower(), m.start(), m.end()) for m in _REGEX_PALAVRAS.finditer(texto)]


def _relu(x: np.ndarray) -> np.ndarray:
    return cast(np.ndarray, np.maximum(x, 0.0))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x64: np.ndarray = x.astype(np.float64)
    return cast(
        np.ndarray,
        np.where(
            x64 >= 0.0,
            1.0 / (1.0 + np.exp(-x64)),
            np.exp(x64) / (1.0 + np.exp(x64)),
        ).astype(np.float32),
    )


def _linear_fp16(x: np.ndarray, w_f16: np.ndarray, b_f32: np.ndarray) -> np.ndarray:
    return cast(np.ndarray, x @ w_f16.astype(np.float32, copy=False).T + b_f32)


class ExtratorGLiNER2NumPy:
    """Executor zero-torch de ``GLiNER2.extract_entities`` com OpenVINO + NumPy."""

    def __init__(
        self,
        *,
        infer_request: Any,
        tokenizer: Any,
        pesos: dict[str, np.ndarray],
        max_width: int = 8,
    ) -> None:
        self._req = infer_request
        self._tok = tokenizer
        self._w = pesos
        self._max_width = int(max_width)
        self._cache_tok: dict[str, list[int]] = {}

    @classmethod
    def carregar(
        cls,
        openvino_xml: Path | str | None,
        *,
        num_threads: int = 4,
    ) -> ExtratorGLiNER2NumPy | None:
        if openvino_xml is None:
            return None
        xml_path = Path(openvino_xml)
        ov_dir = xml_path.parent
        heads_path = ov_dir / "gliner2_heads.safetensors"
        cfg_path = ov_dir / "config.json"
        tok_path = ov_dir / "tokenizer.json"
        if not (xml_path.is_file() and heads_path.is_file() and cfg_path.is_file() and tok_path.is_file()):
            return None

        from safetensors import safe_open
        from tokenizers import Tokenizer

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        max_width = int(cfg.get("max_width", 8))
        tok = Tokenizer.from_file(str(tok_path))

        pesos: dict[str, np.ndarray] = {}
        with safe_open(str(heads_path), framework="numpy") as f:
            for k in f.keys():
                if k.startswith(("encoder.", "classifier.")):
                    continue
                arr = f.get_tensor(k)
                if arr.ndim == 2 and np.issubdtype(arr.dtype, np.floating):
                    pesos[k] = arr.astype(np.float16, copy=False)
                else:
                    pesos[k] = arr.astype(np.float32, copy=False)

        compiled = obter_core_openvino().compile_model(
            str(xml_path),
            "CPU",
            {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": int(num_threads)},
        )
        liberar_memoria_arena()
        return cls(
            infer_request=compiled.create_infer_request(),
            tokenizer=tok,
            pesos=pesos,
            max_width=max_width,
        )

    def _encode_tok(self, token: str) -> list[int]:
        cached = self._cache_tok.get(token)
        if cached is not None:
            return cached
        ids = list(self._tok.encode(token, add_special_tokens=False).ids)
        if len(self._cache_tok) < 4096:
            self._cache_tok[token] = ids
        return ids

    def extrair(
        self,
        pergunta: str,
        rotulos: list[str],
        *,
        threshold: float = 0.30,
    ) -> list[SpanExtraido]:
        if not pergunta or not rotulos:
            return []
        palavras = _dividir_palavras(pergunta)
        if not palavras:
            return []

        text_tokens = [p[0] for p in palavras]
        start_map = [p[1] for p in palavras]
        end_map = [p[2] for p in palavras]

        schema = ["(", "[P]", "entities", "("]
        for rot_label in rotulos:
            schema.extend(("[E]", rot_label))
        schema.extend((")", ")"))

        schema_marker_indices = {1}
        schema_marker_indices.update(range(4, len(schema) - 2, 2))
        combined = [*schema, "[SEP_TEXT]", *text_tokens]
        sep_idx = len(schema)

        subword_ids: list[int] = []
        schema_special_pos: list[int] = []
        text_word_first_pos: list[int] = []
        for idx, tok in enumerate(combined):
            pos = len(subword_ids)
            subword_ids.extend(self._encode_tok(tok))
            if idx < sep_idx and idx in schema_marker_indices:
                schema_special_pos.append(pos)
            elif idx > sep_idx:
                text_word_first_pos.append(pos)

        ids_arr: np.ndarray = np.asarray([subword_ids], dtype=np.int64)
        mask_arr = np.ones_like(ids_arr)
        saida = self._req.infer({"input_ids": ids_arr, "attention_mask": mask_arr})
        hidden = np.asarray(next(iter(saida.values())), dtype=np.float32)[0]

        schema_embs = hidden[schema_special_pos]
        text_embs = hidden[text_word_first_pos]

        # count_pred
        h_cnt = _relu(_linear_fp16(schema_embs[0], self._w["count_pred.0.weight"], self._w["count_pred.0.bias"]))
        logits_cnt = _linear_fp16(h_cnt, self._w["count_pred.2.weight"], self._w["count_pred.2.bias"])
        if int(np.argmax(logits_cnt)) <= 0:
            return []

        # count_embed (t=0 para entities)
        pc_emb = schema_embs[1:]
        pos0 = self._w["count_embed.pos_embedding.weight"][0]
        gi = _linear_fp16(pos0, self._w["count_embed.gru.weight_ih_l0"], self._w["count_embed.gru.bias_ih_l0"])
        gh = _linear_fp16(pc_emb, self._w["count_embed.gru.weight_hh_l0"], self._w["count_embed.gru.bias_hh_l0"])
        i_r, i_z, i_n = np.split(gi, 3, axis=-1)
        h_r, h_z, h_n = np.split(gh, 3, axis=-1)
        r = _sigmoid(i_r + h_r)
        z = _sigmoid(i_z + h_z)
        n = np.tanh(i_n + r * h_n)
        h1 = (1.0 - z) * n + z * pc_emb
        cat_q = np.concatenate([h1, pc_emb], axis=-1)
        q_h = _relu(_linear_fp16(cat_q, self._w["count_embed.projector.0.weight"], self._w["count_embed.projector.0.bias"]))
        queries = _linear_fp16(q_h, self._w["count_embed.projector.2.weight"], self._w["count_embed.projector.2.bias"])

        # SpanMarkerV0 sobre spans válidos (0 <= s <= e < L, e - s < max_width)
        L = text_embs.shape[0]
        ps_h = _relu(_linear_fp16(text_embs, self._w["span_rep.span_rep_layer.project_start.0.weight"], self._w["span_rep.span_rep_layer.project_start.0.bias"]))
        start_rep = _linear_fp16(ps_h, self._w["span_rep.span_rep_layer.project_start.3.weight"], self._w["span_rep.span_rep_layer.project_start.3.bias"])
        pe_h = _relu(_linear_fp16(text_embs, self._w["span_rep.span_rep_layer.project_end.0.weight"], self._w["span_rep.span_rep_layer.project_end.0.bias"]))
        end_rep = _linear_fp16(pe_h, self._w["span_rep.span_rep_layer.project_end.3.weight"], self._w["span_rep.span_rep_layer.project_end.3.bias"])

        s_list = []
        e_list = []
        for s in range(L):
            lim_e = min(L, s + self._max_width)
            for e in range(s, lim_e):
                s_list.append(s)
                e_list.append(e)
        s_idx: np.ndarray = np.asarray(s_list, dtype=np.int64)
        e_idx: np.ndarray = np.asarray(e_list, dtype=np.int64)

        cat_span = _relu(np.concatenate([start_rep[s_idx], end_rep[e_idx]], axis=-1))
        out_h = _relu(_linear_fp16(cat_span, self._w["span_rep.span_rep_layer.out_project.0.weight"], self._w["span_rep.span_rep_layer.out_project.0.bias"]))
        span_vecs = _linear_fp16(out_h, self._w["span_rep.span_rep_layer.out_project.3.weight"], self._w["span_rep.span_rep_layer.out_project.3.bias"])
        scores = _sigmoid(queries @ span_vecs.T)

        out: list[SpanExtraido] = []
        for idx_rot, rot in enumerate(rotulos):
            row = scores[idx_rot]
            hit_pos = np.flatnonzero(row >= threshold)
            if not hit_pos.size:
                continue
            brutos: list[tuple[str, float, int, int]] = []
            for p in hit_pos.tolist():
                cs = start_map[s_list[p]]
                ce = end_map[e_list[p]]
                txt = pergunta[cs:ce].strip()
                if txt:
                    brutos.append((txt, float(row[p]), cs, ce))
            brutos.sort(key=lambda item: item[1], reverse=True)
            aceitos: list[tuple[str, float, int, int]] = []
            for cand in brutos:
                c_ini, c_fim = cand[2], cand[3]
                if any(c_ini < ex[3] and ex[2] < c_fim for ex in aceitos):
                    continue
                aceitos.append(cand)
            for txt, sc, cs, ce in aceitos:
                out.append(SpanExtraido(texto=txt, rotulo=str(rot), inicio=cs, fim=ce, score=sc))
        return out


__all__ = ["ExtratorGLiNER2NumPy"]
