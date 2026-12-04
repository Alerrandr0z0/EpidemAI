"""Contratos dimensionais da perda, sem pesos ou rede externos."""
import pytest
import torch

from experiments.dataset_analitico.treino_nlu import perda_multitarefa


@pytest.mark.parametrize(("versao", "k"), [("1.0.0", 4), ("2.0.0", 5)])
def test_perda_contrato_forward_backward(versao, k):
    saidas = {
        "bio": torch.randn(2, 3, requires_grad=True),
        "decisoes": torch.randn(1, k, requires_grad=True),
        "dependencias": torch.randn(1, 1, requires_grad=True),
    }
    alvos = {"bio": torch.tensor([1, 2]), "decisoes": torch.tensor([k - 1]),
             "dependencias": torch.zeros(1, 1)}
    perda = perda_multitarefa(saidas, alvos, versao_contrato=versao,
                             pesos_classes_decisao=[1.] * k)
    perda.backward()
    assert torch.isfinite(perda)
    assert saidas["decisoes"].grad is not None


def test_perda_nao_infere_versao_por_pesos():
    saidas = {"bio": torch.zeros(1, 3), "decisoes": torch.zeros(1, 5),
              "dependencias": torch.zeros(1, 1)}
    alvos = {"bio": torch.tensor([1]), "decisoes": torch.tensor([4]),
             "dependencias": torch.zeros(1, 1)}
    with pytest.raises(ValueError, match="decis"):
        perda_multitarefa(saidas, alvos, pesos_classes_decisao=[1.] * 5)


def test_perda_rejeita_alvo_fora_contrato():
    saidas = {"bio": torch.zeros(1, 3), "decisoes": torch.zeros(1, 4),
              "dependencias": torch.zeros(1, 1)}
    alvos = {"bio": torch.tensor([1]), "decisoes": torch.tensor([4]),
             "dependencias": torch.zeros(1, 1)}
    with pytest.raises(ValueError, match="alvo"):
        perda_multitarefa(saidas, alvos)


def test_modelo_k5_com_tokenizer_encoder_falsos_backward():
    from torch import nn
    from epidemai.nlu.modelo_nlu import ModeloNLU
    from experiments.dataset_analitico.treino_nlu import montar_exemplo
    from test_contrato_nlu_unificado import anotacao, componente
    from test_tokens_nlu import TokenizerFalso

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(1100, 8)

        def forward(self, input_ids, attention_mask):
            return (self.embedding(input_ids),)

    ouro = anotacao([componente("a", "Óbito", 0, 5)], pergunta="Óbito", historico=[])
    dados = ouro.model_dump()
    dados["versao"] = "2.0.0"
    dados["componentes"][0]["decisao"] = "documental"
    ouro = type(ouro).model_validate(dados)
    ex = montar_exemplo(ouro, TokenizerFalso(), limite=16, orcamento_tokens=100)
    assert ex["alvos"]["decisoes"].tolist() == [4]
    modelo = ModeloNLU(Encoder(), dimensao=8, versao_contrato="2.0.0")
    saidas = modelo(**{k: ex[k] for k in ("input_ids", "attention_mask", "ordem_global")},
                    spans=ex["spans"])
    perda = perda_multitarefa(saidas, ex["alvos"], versao_contrato="2.0.0")
    perda.backward()
    assert saidas["decisoes"].shape == (1, 5)
    assert modelo.encoder.embedding.weight.grad is not None
