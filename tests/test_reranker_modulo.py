"""A fábrica de cross-encoder preserva janela e dtype."""
from __future__ import annotations

import sys
import types


class _FakeConfig:
    max_position_embeddings = 514


class _FakeModel:
    config = _FakeConfig()


class _FakeCrossEncoder:
    chamadas: list[tuple[str, dict]] = []
    max_seq_length = 0

    def __init__(self, nome: str, **kwargs):
        self.nome = nome
        self.kwargs = kwargs
        self.model = _FakeModel()
        self.max_seq_length = kwargs.get("max_length", 0)
        type(self).chamadas.append((nome, kwargs))


def _instalar_fake(monkeypatch):
    modulo = types.ModuleType("sentence_transformers")
    modulo.CrossEncoder = _FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", modulo)
    _FakeCrossEncoder.chamadas.clear()


def test_passa_dtype_e_max_length(monkeypatch):
    _instalar_fake(monkeypatch)
    from epidemai.rag.recuperacao.reranker import criar_cross_encoder

    criar_cross_encoder("modelo", max_length=512, dtype="float32")
    _, kwargs = _FakeCrossEncoder.chamadas[-1]
    assert kwargs["max_length"] == 512
    assert kwargs["model_kwargs"] == {"dtype": "float32"}
    assert kwargs["trust_remote_code"] is False


def test_limita_janela_ao_max_position_embeddings(monkeypatch):
    _instalar_fake(monkeypatch)
    from epidemai.rag.recuperacao.reranker import criar_cross_encoder

    ce = criar_cross_encoder("modelo", max_length=600)
    assert ce.max_seq_length == 512
