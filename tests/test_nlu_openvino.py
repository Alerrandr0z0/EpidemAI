"""Testes unitários da carga OpenVINO NumPy em `epidemai.nlu.servico`."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
import torch

from epidemai.nlu.contrato_nlu_unificado import decisoes_para_versao
from epidemai.nlu.modelo_nlu import ModeloNLU
from epidemai.nlu.runtime_numpy import MotorNLUNumPy
from epidemai.nlu.servico import ServicoNLU


class _DummyEnc(torch.nn.Module):
    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.proj = torch.nn.Linear(hidden, hidden)

    def forward(self, input_ids, attention_mask):
        return (torch.zeros((input_ids.shape[0], input_ids.shape[1], 8)),)


def _preparar_artefatos_ov(tmp_path: Path) -> tuple[Path, str, Path, dict]:
    revisao = "a" * 40
    cfg = {
        "limite": 32,
        "orcamento_tokens": 64,
        "versao_contrato": "2.0.0",
        "classes_decisao": list(decisoes_para_versao("2.0.0")),
        "revisao": revisao,
        "cabecas_v5": True,
        "cabecas_v6": True,
        "cabecas_v7": True,
        "usar_crf": True,
        "decodificacao_global_dag": True,
        "knn_bank_tamanho": 0,
    }
    modelo = ModeloNLU(_DummyEnc(8), dimensao=8, versao_contrato="2.0.0")
    ckpt = tmp_path / "melhor_fp16.pt"
    torch.save({"modelo": modelo.state_dict(), "config": cfg}, ckpt)
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()

    ov_dir = tmp_path / "ov"
    ov_dir.mkdir()
    ov_xml = ov_dir / "norberto_encoder_int8.xml"
    ov_xml.write_text("<net/>", encoding="utf-8")
    heads = {k: v.contiguous() for k, v in modelo.state_dict().items() if not k.startswith(("encoder.", "relacao_temporal."))}
    heads_path = ov_dir / "norberto_heads.safetensors"
    save_file(heads, str(heads_path))

    tok = Tokenizer(models.WordLevel(vocab={"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3, "casos": 4}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(ov_dir / "tokenizer.json"))

    (ov_dir / "norberto_meta.json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": sha,
                "heads_sha256": hashlib.sha256(heads_path.read_bytes()).hexdigest(),
                "hidden_size": 8,
                "token_especiais": {"inicio": 1, "fim": 2, "pad": 3},
                "config": cfg,
            }
        ),
        encoding="utf-8",
    )
    return ckpt, sha, ov_xml, cfg


def test_servico_nlu_carrega_motor_numpy_openvino_e_tolera_chaves_legadas(tmp_path: Path, monkeypatch) -> None:
    from epidemai.nlu import servico as servico_mod

    ckpt, sha, ov_xml, cfg = _preparar_artefatos_ov(tmp_path)
    chamadas: list[tuple] = []

    class _FakeCompiled:
        def create_infer_request(self):
            return SimpleNamespace(infer=lambda inp: {"last_hidden_state": np.zeros((1, inp["input_ids"].shape[1], 8), dtype=np.float32)})

    class _FakeCore:
        def compile_model(self, path: str, device: str, hints: dict):
            chamadas.append((path, device, hints))
            return _FakeCompiled()

    monkeypatch.setattr(servico_mod, "obter_core_openvino", lambda: _FakeCore())
    srv = ServicoNLU(
        checkpoint=ckpt,
        base="dummy",
        revisao=cfg["revisao"],
        config=cfg,
        sha256_checkpoint=sha,
        openvino_xml=ov_xml,
    )
    assert isinstance(srv._motor_numpy, MotorNLUNumPy)
    assert srv._modelo is None
    assert srv._openvino_ativo is True
    assert chamadas == [(str(ov_xml), "CPU", {"PERFORMANCE_HINT": "LATENCY"})]


def test_servico_nlu_fallback_pytorch_quando_openvino_ausente(tmp_path: Path, monkeypatch) -> None:
    import transformers

    ckpt, sha, _, cfg = _preparar_artefatos_ov(tmp_path)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", classmethod(lambda cls, *a, **kw: SimpleNamespace(hidden_size=8)))
    monkeypatch.setattr(transformers.AutoModel, "from_config", classmethod(lambda cls, *a, **kw: _DummyEnc(8)))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: SimpleNamespace(is_fast=True)))

    srv = ServicoNLU(
        checkpoint=ckpt,
        base="dummy",
        revisao=cfg["revisao"],
        config=cfg,
        sha256_checkpoint=sha,
        openvino_xml=tmp_path / "inexistente.xml",
    )
    assert srv._motor_numpy is None
    assert isinstance(srv._modelo, ModeloNLU)
    assert srv._openvino_ativo is False
