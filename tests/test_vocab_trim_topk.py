"""Testes unitários para poda Top-K (Tardelli-style) e pad_id dinâmico no OpenVinoReranker."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from epidemai.core.vocab_trim import (
    podar_tokenizer_bpe_json,
    podar_tokenizer_unigram_json,
)


def test_podar_unigram_vocab_alvo_e_frequencias() -> None:
    vocab = [
        ["<unk>", 0.0],
        ["<s>", 0.0],
        ["</s>", 0.0],
        ["<pad>", 0.0],
        ["▁a", -1.0],
        ["▁saúde", -2.0],
        ["▁caso", -2.5],
        ["▁raro", -3.0],
        ["▁xyz", -4.0],
        ["▁extra", -5.0],
    ]
    tj = {
        "model": {"type": "Unigram", "unk_id": 0, "vocab": vocab},
        "added_tokens": [{"id": 1, "content": "<s>"}, {"id": 2, "content": "</s>"}, {"id": 3, "content": "<pad>"}],
        "post_processor": {
            "type": "RobertaProcessing",
            "sep": ["</s>", 2],
            "cls": ["<s>", 1],
        },
    }
    freq = {5: 100, 6: 50}  # '▁saúde' e '▁caso' mais frequentes
    res = podar_tokenizer_unigram_json(tj, vocab_alvo=7, frequencias=freq)

    assert res.vocab_podado == 7
    kept_pieces = {e[0] for e in res.tokenizer_json["model"]["vocab"]}
    assert {"<unk>", "<s>", "</s>", "<pad>", "▁saúde", "▁caso"}.issubset(kept_pieces)
    pp = res.tokenizer_json["post_processor"]
    assert pp["sep"] == ["</s>", res.old_to_new[2]]
    assert pp["cls"] == ["<s>", res.old_to_new[1]]


def test_podar_bpe_vocab_alvo_e_consistencia_merges() -> None:
    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "a": 3,
        "b": 4,
        "c": 5,
        "d": 6,
        "ab": 7,
        "cd": 8,
        "abcd": 9,
    }
    merges = ["a b", "c d", "ab cd"]
    tj = {
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "added_tokens": [{"id": 0, "content": "<pad>"}, {"id": 1, "content": "<bos>"}, {"id": 2, "content": "<eos>"}],
    }
    res = podar_tokenizer_bpe_json(tj, vocab_alvo=8, frequencias={7: 100})
    assert res.vocab_podado <= 8
    new_vocab = res.tokenizer_json["model"]["vocab"]
    for m in res.tokenizer_json["model"]["merges"]:
        a, b = m.split(" ", 1)
        assert a in new_vocab and b in new_vocab and (a + b) in new_vocab


def test_openvino_reranker_resolve_pad_id_dinamico(tmp_path: Path, monkeypatch) -> None:
    from tokenizers import Tokenizer, models

    from epidemai.core import openvino_runtime as rt
    from epidemai.rag.recuperacao.openvino_reranker import OpenVinoReranker

    for pad_tok, expected_id in (("<pad>", 1), ("[PAD]", 2)):
        d = tmp_path / f"dir_{expected_id}"
        d.mkdir()
        (d / "openvino_model_int8.xml").write_text("<net/>", encoding="utf-8")
        vocab = {"<unk>": 0, pad_tok: expected_id, "srag": 3}
        tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
        tok.save(str(d / "tokenizer.json"))

        class _FakeCore:
            def read_model(self, p):
                return object()

            def compile_model(self, m, dev, props=None):
                return SimpleNamespace(inputs=[], __call__=lambda *a, **kw: [np.array([[0.1]], dtype=np.float32)])

        monkeypatch.setattr(rt, "obter_core_openvino", lambda: _FakeCore())
        rr = OpenVinoReranker(d)
        rr.carregar()
        assert rr._rust_tokenizer.padding["pad_id"] == expected_id
        assert rr._rust_tokenizer.padding["pad_token"] == pad_tok


def test_config_prefere_reranker_trim64k_quando_presente(tmp_path: Path, monkeypatch) -> None:
    from epidemai.core import config as cfg_mod

    raiz_fake = tmp_path
    trim_dir = raiz_fake / "data" / "models" / "mMiniLM-L6-v2-pt-v2-ov-trim64k-int8"
    legacy_dir = raiz_fake / "data" / "models" / "unicamp-dl--mMiniLM-L6-v2-pt-v2-openvino-int8"
    monkeypatch.setattr(cfg_mod, "RAIZ", raiz_fake)

    assert cfg_mod._default_openvino_reranker_dir() == legacy_dir

    trim_dir.mkdir(parents=True)
    (trim_dir / "openvino_model_int8.xml").write_text("<net/>", encoding="utf-8")
    assert cfg_mod._default_openvino_reranker_dir() == trim_dir
