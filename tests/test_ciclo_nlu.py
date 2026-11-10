import torch
from torch import nn

from experiments.dataset_analitico.ciclo_nlu import avaliar_desenvolvimento
from experiments.dataset_analitico.decodificacao_nlu import LimiaresNLU
from experiments.dataset_analitico.treino_nlu import montar_exemplo
from test_contrato_nlu_unificado import anotacao, componente
from test_tokens_nlu import TokenizerFalso


class ModeloSemDependencia(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(0.))

    def forward(self, input_ids, attention_mask, ordem_global, spans):
        n = len(spans)
        return {"bio": torch.tensor([[-10., 10., -10.], [10., -10., -10.], [-10., 10., -10.]]),
                "decisoes": torch.tensor([[-10., 10., -10., -10.], [10., -10., -10., -10.]])[:n],
                "dependencias": torch.full((n, n), -10.)}


def test_calibracao_conta_desbloqueio_por_aresta_omitida():
    ouro = anotacao([componente("a", "Óbito", 0, 5, decisao="clarificar"),
                     componente("b", "SP", 9, 11, depende_de=["a"])],
                    pergunta="Óbito em SP", historico=[])
    exemplo = montar_exemplo(ouro, TokenizerFalso(), limite=32, orcamento_tokens=100)
    dev = avaliar_desenvolvimento(ModeloSemDependencia(), [exemplo],
                                 LimiaresNLU(bio=.5, decisao=.5, dependencia=.5, margem_dependencia=.1))
    assert dev["execucoes_indevidas"] == 1
