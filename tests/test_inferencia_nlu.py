import torch
from torch import nn

from experiments.dataset_analitico.contrato_nlu_unificado import EntradaNLU
from experiments.dataset_analitico.decodificacao_nlu import LimiaresNLU
from experiments.dataset_analitico.inferencia_nlu import prever_entrada
from test_tokens_nlu import TokenizerFalso


class ModeloRoteiro(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(0.0))
        self.spans_recebidos = []

    def forward(self, input_ids, attention_mask, ordem_global, spans):
        self.spans_recebidos.append(spans)
        bio = torch.tensor([[10., -10., -10.], [10., -10., -10.],
                            [-10., 10., -10.], [-10., -10., 10.], [-10., -10., 10.]])
        return {"bio": bio, "decisoes": torch.tensor([[10., -10., -10., -10.]])[:len(spans)],
                "dependencias": torch.full((len(spans), len(spans)), -10.)}


def test_inferencia_duas_passagens_sem_ouro_e_restaura_modo():
    modelo = ModeloRoteiro()
    entrada = EntradaNLU(pergunta="Óbito em SP", historico=["Ano anterior"])
    resultado = prever_entrada(modelo, entrada, TokenizerFalso(), limite=32, orcamento_tokens=100,
                              limiares=LimiaresNLU(bio=.5, decisao=.5, dependencia=.5, margem_dependencia=.1))
    assert modelo.spans_recebidos == [[], [(2, 5)]]
    assert resultado.componentes[0].trecho.texto == "Óbito em SP"
    assert modelo.training is True


def test_excesso_nao_chama_encoder():
    modelo = ModeloRoteiro()
    resultado = prever_entrada(modelo, EntradaNLU(pergunta="Óbito em SP", historico=[]),
                              TokenizerFalso(), limite=32, orcamento_tokens=1,
                              limiares=LimiaresNLU(bio=.5, decisao=.5, dependencia=.5, margem_dependencia=.1))
    assert resultado.esclarecimento
    assert modelo.spans_recebidos == []
