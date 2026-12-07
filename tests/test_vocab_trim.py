"""Testes unitários do Vocabulary Trimming Tier 1 (Unigram e BPE) e carga leve."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from tokenizers import Tokenizer

from epidemai.consultas.planejador_encoder import _carregar_gliner2_openvino_leve
from epidemai.core.vocab_trim import (
    eh_token_charset_pt_en,
    podar_tokenizer_bpe_json,
    podar_tokenizer_unigram_json,
)


def test_core_vocab_trim_nao_importa_ml_ou_web() -> None:
    codigo = """
import sys
import epidemai.core.vocab_trim
proibidos = {'torch', 'transformers', 'sentence_transformers', 'openvino', 'fastapi'}
carregados = {m for m in sys.modules if m in proibidos or any(m.startswith(p + '.') for p in proibidos)}
assert not carregados, sorted(carregados)
"""
    raiz = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-c", codigo],
        env=dict(os.environ, PYTHONPATH=str(raiz / "src")),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_eh_token_charset_pt_en_filtra_scripts_estrangeiros() -> None:
    for aceito in ("▁saúde", "ação", "º", "ª", "µg/mL", "≤", "≥", "α", "<0x0A>", "▁", "2024"):
        assert eh_token_charset_pt_en(aceito) is True
    for rejeitado in ("▁Москва", "▁東京", "مرحبا", "서울", "ế", "ş"):
        assert eh_token_charset_pt_en(rejeitado) is False


def test_podar_tokenizer_unigram_preserva_especiais_e_byte_fallback() -> None:
    tj = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "special": True},
            {"id": 1, "content": "[CLS]", "special": True},
            {"id": 2, "content": "[SEP]", "special": True},
            {"id": 3, "content": "[UNK]", "special": True},
            {"id": 7, "content": "[P]", "special": True},
        ],
        "post_processor": {
            "type": "TemplateProcessing",
            "special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]}},
        },
        "model": {
            "type": "Unigram",
            "unk_id": 3,
            "vocab": [
                ["[PAD]", 0.0],
                ["[CLS]", 0.0],
                ["[SEP]", 0.0],
                ["[UNK]", 0.0],
                ["<0x0A>", 0.0],
                ["▁Москва", -5.0],
                ["▁casos", -2.0],
            ],
        },
    }
    res = podar_tokenizer_unigram_json(tj)
    assert res.vocab_original == 8
    assert res.vocab_podado == 7
    assert res.old_to_new[0] == 0
    assert res.old_to_new[3] == 3
    assert res.old_to_new[7] == 6
    assert 5 not in res.old_to_new


def test_podar_tokenizer_bpe_preserva_fecho_transitivo_de_merges() -> None:
    import json

    tj = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "vocab": {
                "<pad>": 0,
                "<unk>": 1,
                "a": 2,
                "b": 3,
                "ab": 4,
                "ж": 5,
                "жж": 6,
            },
            "merges": [["a", "b"], ["ж", "ж"]],
        },
    }
    res = podar_tokenizer_bpe_json(tj)
    assert res.vocab_original == 7
    assert res.vocab_podado == 5
    assert res.tokenizer_json["model"]["merges"] == [["a", "b"]]
    rtok = Tokenizer.from_str(json.dumps(res.tokenizer_json))
    assert rtok.encode("ab").ids == [res.old_to_new[4]]


def test_carregar_gliner2_openvino_leve_retorna_none_sem_auxiliares(tmp_path: Path) -> None:
    xml = tmp_path / "gliner2_encoder.xml"
    xml.write_text("<net/>", encoding="utf-8")
    assert _carregar_gliner2_openvino_leve(None) is None
    assert _carregar_gliner2_openvino_leve(xml) is None
