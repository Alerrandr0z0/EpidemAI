"""Testes unitários para poda Top-K (Tardelli-style) em tokenizers BPE e Unigram."""
from __future__ import annotations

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
    freq = {5: 100, 6: 50}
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
