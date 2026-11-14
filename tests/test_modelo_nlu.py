import pytest
from torch import nn

from experiments.dataset_analitico.contrato_nlu_unificado import EntradaNLU
from experiments.dataset_analitico.modelo_nlu import ModeloNLU
from experiments.dataset_analitico.tokens_nlu import preparar_entrada
from test_tokens_nlu import TokenizerFalso


class EncoderFalso(nn.Module):
    def __init__(self, dimensao=8):
        super().__init__()
        self.embedding = nn.Embedding(1000, dimensao)
        self.chamadas = 0

    def forward(self, input_ids, attention_mask):
        self.chamadas += 1
        return (self.embedding(input_ids),)


def preparar(pergunta="um dois três quatro cinco seis sete oito", limite=16):
    return preparar_entrada(
        EntradaNLU(pergunta=pergunta, historico=[]),
        TokenizerFalso(), limite=limite, orcamento_tokens=100,
    )


def test_encoder_compartilhado_e_formas():
    entrada = preparar()
    encoder = EncoderFalso()
    modelo = ModeloNLU(encoder=encoder, dimensao=8)

    saidas = modelo(
        input_ids=entrada["input_ids"],
        attention_mask=entrada["attention_mask"],
        ordem_global=entrada["ordem_global"],
        spans=[(0, 2), (2, 4)],
    )

    assert encoder.chamadas == 1
    assert saidas["bio"].shape == (8, 3)
    assert saidas["decisoes"].shape == (2, 4)
    assert saidas["dependencias"].shape == (2, 2)
    assert saidas["dependencias"][0, 0].item() < -1e8

    perda = sum(saida.sum() for saida in saidas.values())
    perda.backward()
    assert encoder.embedding.weight.grad is not None
    assert encoder.embedding.weight.grad.abs().sum() > 0
    assert modelo.bio.weight.grad is not None
    assert modelo.decisao.weight.grad is not None
    assert modelo.dependencia[0].weight.grad is not None


def test_span_cruza_bloco_e_invalido():
    entrada = preparar(limite=8)
    assert len(entrada["input_ids"]) >= 2

    modelo = ModeloNLU(encoder=EncoderFalso(), dimensao=8)
    saidas = modelo(
        input_ids=entrada["input_ids"],
        attention_mask=entrada["attention_mask"],
        ordem_global=entrada["ordem_global"],
        spans=[(4, 8)],
    )
    assert saidas["decisoes"].shape == (1, 4)

    with pytest.raises(ValueError):
        modelo(
            input_ids=entrada["input_ids"],
            attention_mask=entrada["attention_mask"],
            ordem_global=entrada["ordem_global"],
            spans=[(4, 9)],
        )


def test_sem_spans_retorna_tensores_vazios():
    entrada = preparar()
    modelo = ModeloNLU(encoder=EncoderFalso(), dimensao=8)

    saidas = modelo(
        input_ids=entrada["input_ids"],
        attention_mask=entrada["attention_mask"],
        ordem_global=entrada["ordem_global"],
        spans=[],
    )

    assert saidas["decisoes"].shape == (0, 4)
    assert saidas["dependencias"].shape == (0, 0)
    assert saidas["bio"].shape == (8, 3)


def test_span_pooling_sensivel_a_bordas_e_biaffine_gradiente():
    import torch

    torch.manual_seed(7)
    entrada = preparar(pergunta="alfa beta gama gama beta alfa", limite=16)
    modelo = ModeloNLU(encoder=EncoderFalso(), dimensao=8)

    saidas = modelo(
        input_ids=entrada["input_ids"],
        attention_mask=entrada["attention_mask"],
        ordem_global=entrada["ordem_global"],
        spans=[(0, 3), (3, 6)],
    )

    assert not torch.allclose(saidas["decisoes"][0], saidas["decisoes"][1])

    perda = sum(saida.sum() for saida in saidas.values())
    perda.backward()
    assert modelo.projecao_span[0].weight.grad is not None
    assert modelo.projecao_span[0].weight.grad.abs().sum() > 0
    assert modelo.proj_dependente.weight.grad is not None
    assert modelo.proj_dependente.weight.grad.abs().sum() > 0
    assert modelo.proj_prerequisito.weight.grad is not None
    assert modelo.proj_prerequisito.weight.grad.abs().sum() > 0
    assert modelo.dependencia_bilinear.weight.grad is not None
    assert modelo.dependencia_bilinear.weight.grad.abs().sum() > 0


def test_forward_recorta_padding_final_preservando_saida():
    import torch

    class EncoderObservador(EncoderFalso):
        def __init__(self, dimensao=8):
            super().__init__(dimensao=dimensao)
            self.larguras = []

        def forward(self, input_ids, attention_mask):
            self.larguras.append(input_ids.shape[1])
            return super().forward(input_ids, attention_mask)

    torch.manual_seed(11)
    entrada_longa = preparar(pergunta="um dois três quatro", limite=64)
    torch.manual_seed(11)
    entrada_curta = preparar(pergunta="um dois três quatro", limite=8)

    encoder = EncoderObservador(dimensao=8)
    modelo = ModeloNLU(encoder=encoder, dimensao=8)
    modelo.eval()
    saidas_longa = modelo(
        input_ids=entrada_longa["input_ids"],
        attention_mask=entrada_longa["attention_mask"],
        ordem_global=entrada_longa["ordem_global"],
        spans=[(0, 2), (2, 4)],
    )
    saidas_curta = modelo(
        input_ids=entrada_curta["input_ids"],
        attention_mask=entrada_curta["attention_mask"],
        ordem_global=entrada_curta["ordem_global"],
        spans=[(0, 2), (2, 4)],
    )
    assert encoder.larguras == [6, 6]
    for chave in ("bio", "decisoes", "dependencias"):
        assert torch.allclose(saidas_longa[chave], saidas_curta[chave])
