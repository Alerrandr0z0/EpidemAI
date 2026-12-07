"""Testes de paridade matemática e isolamento zero-torch para Stage 2 (3c)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from safetensors.numpy import save_file as save_np
import torch


def test_motor_nlu_numpy_paridade_com_pytorch() -> None:
    from epidemai.nlu.modelo_nlu import ModeloNLU
    from epidemai.nlu.runtime_numpy import MotorNLUNumPy

    torch.manual_seed(42)
    hidden = 16
    modelo = ModeloNLU(
        torch.nn.Identity(),
        dimensao=hidden,
        cabecas_v5=True,
        cabecas_v6=True,
        usar_crf=True,
        versao_contrato="2.0.0",
    )
    modelo.eval()

    heads_np = {
        k: v.detach().cpu().numpy()
        for k, v in modelo.state_dict().items()
        if not k.startswith("encoder.")
    }
    motor = MotorNLUNumPy(
        infer_request=SimpleNamespace(infer=lambda x: {}),
        tokenizer=SimpleNamespace(),
        pesos_heads=heads_np,
        id_inicio=3,
        id_fim=4,
        id_pad=5,
        cabecas_v5=True,
        cabecas_v6=True,
        usar_crf=True,
        versao_contrato="2.0.0",
    )

    estados_t = torch.randn((12, hidden), dtype=torch.float32)
    estados_np = estados_t.numpy()
    spans = [(1, 4), (5, 8), (9, 12)]

    with torch.no_grad():
        bio_t = modelo._emitir_bio(estados_t).numpy()
        saidas_t = modelo.prever_spans(estados_t, spans)
        dec_t = saidas_t["decisoes"].numpy()
        dep_t = saidas_t["dependencias"].numpy()

    bio_np = motor._emitir_bio(estados_np)
    saidas_np = motor.prever_spans(estados_np, spans)

    assert np.allclose(bio_np, bio_t, atol=1e-4)
    assert np.allclose(saidas_np["decisoes"], dec_t, atol=1e-4)
    assert np.allclose(saidas_np["dependencias"], dep_t, atol=1e-4)


def test_extrator_gliner2_numpy_nms_e_math(tmp_path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    from epidemai.consultas.gliner2_numpy import ExtratorGLiNER2NumPy

    vocab = {
        "[UNK]": 0, "(": 1, "[P]": 2, "entities": 3, "[E]": 4, ")": 5,
        "[SEP_TEXT]": 6, "ano": 7, "casos": 8, "2024": 9,
    }
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))

    D = 4
    pesos = {
        "count_pred.0.weight": np.eye(D, dtype=np.float32),
        "count_pred.0.bias": np.zeros(D, dtype=np.float32),
        "count_pred.2.weight": np.array([[0, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32),
        "count_pred.2.bias": np.zeros(2, dtype=np.float32),
        "count_embed.pos_embedding.weight": np.zeros((2, D), dtype=np.float32),
        "count_embed.gru.weight_ih_l0": np.zeros((3 * D, D), dtype=np.float32),
        "count_embed.gru.bias_ih_l0": np.zeros(3 * D, dtype=np.float32),
        "count_embed.gru.weight_hh_l0": np.zeros((3 * D, D), dtype=np.float32),
        "count_embed.gru.bias_hh_l0": np.zeros(3 * D, dtype=np.float32),
        "count_embed.projector.0.weight": np.concatenate([np.eye(D), np.eye(D)], axis=1).astype(np.float32),
        "count_embed.projector.0.bias": np.zeros(D, dtype=np.float32),
        "count_embed.projector.2.weight": np.eye(D, dtype=np.float32),
        "count_embed.projector.2.bias": np.zeros(D, dtype=np.float32),
        "span_rep.span_rep_layer.project_start.0.weight": np.eye(D, dtype=np.float32),
        "span_rep.span_rep_layer.project_start.0.bias": np.zeros(D, dtype=np.float32),
        "span_rep.span_rep_layer.project_start.3.weight": np.eye(D, dtype=np.float32),
        "span_rep.span_rep_layer.project_start.3.bias": np.zeros(D, dtype=np.float32),
        "span_rep.span_rep_layer.project_end.0.weight": np.eye(D, dtype=np.float32),
        "span_rep.span_rep_layer.project_end.0.bias": np.zeros(D, dtype=np.float32),
        "span_rep.span_rep_layer.project_end.3.weight": np.eye(D, dtype=np.float32),
        "span_rep.span_rep_layer.project_end.3.bias": np.zeros(D, dtype=np.float32),
        "span_rep.span_rep_layer.out_project.0.weight": np.concatenate([np.eye(D), np.eye(D)], axis=1).astype(np.float32),
        "span_rep.span_rep_layer.out_project.0.bias": np.zeros(D, dtype=np.float32),
        "span_rep.span_rep_layer.out_project.3.weight": np.eye(D, dtype=np.float32),
        "span_rep.span_rep_layer.out_project.3.bias": np.zeros(D, dtype=np.float32),
    }
    save_np(pesos, str(tmp_path / "gliner2_heads.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"max_width": 4}), encoding="utf-8")

    # Sequence: ( [P] entities ( [E] ano ) ) [SEP_TEXT] casos 2024  -> len=11
    # [P]=1, [E]=4, 'casos'=9, '2024'=10
    def fake_infer(inputs):
        seq_len = inputs["input_ids"].shape[1]
        h = np.zeros((1, seq_len, D), dtype=np.float32)
        h[0, 1, 0] = 5.0  # [P] triggers pred_count = 1
        h[0, 4, 0] = 2.0  # [E] query
        h[0, 10, 0] = 3.0  # '2024'
        return {"out": h}

    extrator = ExtratorGLiNER2NumPy(
        infer_request=SimpleNamespace(infer=fake_infer),
        tokenizer=Tokenizer.from_file(str(tok_path)),
        pesos={k: v.astype(np.float16) if v.ndim == 2 else v for k, v in pesos.items()},
        max_width=4,
    )
    spans = extrator.extrair("casos 2024", ["ano"], threshold=0.6)
    assert len(spans) == 1
    assert spans[0].texto == "2024"
    assert spans[0].rotulo == "ano"


def test_stack_zero_torch_nao_importa_torch_transformers_gliner2() -> None:
    code = (
        "import sys; "
        "import epidemai.nlu.servico, epidemai.nlu.decodificacao_nlu, epidemai.nlu.runtime_numpy, "
        "epidemai.consultas.gliner2_numpy, epidemai.consultas.planejador_encoder, "
        "epidemai.rag.recuperacao.openvino_embedder, epidemai.rag.recuperacao.openvino_reranker; "
        "assert 'torch' not in sys.modules, 'torch imported!'; "
        "assert 'transformers' not in sys.modules, 'transformers imported!'; "
        "assert 'gliner2' not in sys.modules, 'gliner2 imported!'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
