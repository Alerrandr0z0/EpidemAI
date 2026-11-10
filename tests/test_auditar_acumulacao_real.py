from pathlib import Path

import torch
from torch import nn


def test_comparacao_detecta_divisao_incorreta_do_residuo():
    caminho = Path("experiments/dataset_analitico/auditar_acumulacao_real.py")
    assert caminho.is_file(), "procedimento de auditoria reproduzível ainda não existe"
    from experiments.dataset_analitico.auditar_acumulacao_real import comparar

    class Modelo(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(2, 3)
            self.classificador = nn.Linear(3, 4)

        def forward(self, input_ids, attention_mask):
            return self.classificador(torch.tanh(self.encoder(input_ids)))

    torch.manual_seed(42)
    dados = [({"input_ids": torch.tensor([[i / 11, (i % 7) / 7]]),
               "attention_mask": torch.ones((1, 2))}, i % 4) for i in range(11)]
    resultado = comparar(Modelo(), dados, [0.6, 0.9, 2.1, 1.3])
    assert resultado["tensores_fora_tolerancia"] == 0
    assert resultado["passos"] == 2
    assert resultado["controle_incorreto_detectado"] is True
