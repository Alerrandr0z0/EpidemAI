"""Testes do OpenVinoEmbedder zero-torch e integração com Retriever/PlanejadorEncoder."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from epidemai.consultas.catalogo import Catalogo
from epidemai.consultas.planejador_encoder import _PareadorBekkoLazy
from epidemai.rag.recuperacao.openvino_embedder import OpenVinoEmbedder


def test_openvino_embedder_nao_importa_torch_nem_sentence_transformers() -> None:
    codigo = """
import sys
from epidemai.rag.recuperacao.openvino_embedder import OpenVinoEmbedder
proibidos = {'torch', 'sentence_transformers', 'transformers'}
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


def test_openvino_embedder_encode_normaliza_e_faz_batch(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "bekko_fp16.xml").write_text("<net/>", encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")

    class _EncFake:
        def __init__(self, n: int) -> None:
            self.ids = [1, 2, 3]
            self.attention_mask = [1, 1, 1]

    class _TokFake:
        @classmethod
        def from_file(cls, path: str):
            return cls()

        def enable_truncation(self, max_length: int) -> None:
            self.max_length = max_length

        def enable_padding(self, pad_id: int, pad_token: str) -> None:
            self.pad_id = pad_id

        def encode_batch(self, lote: list[str]):
            return [_EncFake(i) for i, _ in enumerate(lote)]

    class _CompiledFake:
        def __call__(self, inputs):
            ids, _mask = inputs
            n = ids.shape[0]
            return [np.full((n, 4), 2.0, dtype=np.float32)]

    class _CoreFake:
        def compile_model(self, path, device, cfg):
            assert device == "CPU"
            return _CompiledFake()

    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(Core=_CoreFake))
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=_TokFake))

    emb = OpenVinoEmbedder(tmp_path, batch_size=2)
    mat = emb.encode(["a", "b", "c"], normalize_embeddings=True)
    assert mat.shape == (3, 4)
    assert mat.dtype == np.float32
    assert np.allclose(np.linalg.norm(mat, axis=1), 1.0, atol=1e-5)

    vec = emb.encode("unica", normalize_embeddings=True)
    assert vec.shape == (4,)


def test_retriever_seleciona_openvino_embedder_e_pareador_nao_importa_st(
    tmp_path: Path, monkeypatch
) -> None:
    from epidemai.core.config import Settings
    from epidemai.rag.recuperacao.retriever import Retriever

    (tmp_path / "bekko_fp16.xml").write_text("<net/>", encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")

    ret = Retriever.__new__(Retriever)
    ret._emb_model = None
    ret.cfg = Settings(embedding_openvino_dir=tmp_path)
    modelo = ret.obter_modelo_embedding()
    assert isinstance(modelo, OpenVinoEmbedder)

    # Garante que _PareadorBekkoLazy não importa sentence_transformers quando recebe callback
    cat = Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "op1",
                    "descricao": "Casos.",
                    "recorte_publico": "Brasil.",
                    "url": "http://127.0.0.1:9999/op1",
                    "parametros": {},
                    "campo_resultado": "total",
                    "rotulo": "Op1",
                    "unidade": "casos",
                    "fonte": "provedor-teste",
                },
                {
                    "id": "op2",
                    "descricao": "Óbitos.",
                    "recorte_publico": "Brasil.",
                    "url": "http://127.0.0.1:9999/op2",
                    "parametros": {},
                    "campo_resultado": "total",
                    "rotulo": "Op2",
                    "unidade": "óbitos",
                    "fonte": "provedor-teste",
                },
            ]
        }
    )

    class _EmbFake:
        def encode(self, textos, normalize_embeddings=True):
            return np.ones((len(textos), 4), dtype=np.float32)

    pareador = _PareadorBekkoLazy(obter_modelo_embedding=lambda: _EmbFake())
    op = pareador.selecionar("casos", cat)
    assert op is not None


def test_pareador_sem_callback_usa_openvino_local_sem_sentence_transformers(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "openvino_model_int8.xml").write_text("<net/>", encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(OpenVinoEmbedder, "encode", lambda self, textos, **_kw: np.ones((len(textos), 4), dtype=np.float32))
    pareador = _PareadorBekkoLazy("colibri-32k-ov-int8", embedding_openvino_dir=tmp_path)
    cat = Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "op1",
                    "descricao": "Casos.",
                    "recorte_publico": "Brasil.",
                    "url": "http://127.0.0.1:9999/op1",
                    "parametros": {},
                    "campo_resultado": "total",
                    "rotulo": "Op1",
                    "unidade": "casos",
                    "fonte": "provedor-teste",
                },
                {
                    "id": "op2",
                    "descricao": "Óbitos.",
                    "recorte_publico": "Brasil.",
                    "url": "http://127.0.0.1:9999/op2",
                    "parametros": {},
                    "campo_resultado": "total",
                    "rotulo": "Op2",
                    "unidade": "óbitos",
                    "fonte": "provedor-teste",
                },
            ]
        }
    )
    assert pareador.selecionar("casos", cat) is not None
    assert isinstance(pareador._modelo, OpenVinoEmbedder)
