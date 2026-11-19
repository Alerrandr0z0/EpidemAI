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


def test_inferir_lote_preparado_agrupa_encoder_e_preserva_excesso():
    from experiments.dataset_analitico.inferencia_nlu import inferir_lote_preparado, inferir_preparado
    from experiments.dataset_analitico.modelo_nlu import ModeloNLU
    from experiments.dataset_analitico.tokens_nlu import preparar_entrada

    class EncContado(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(1000, 8)
            self.chamadas = 0

        def forward(self, input_ids, attention_mask):
            self.chamadas += 1
            return (self.emb(input_ids),)

    torch.manual_seed(5)
    enc = EncContado()
    modelo = ModeloNLU(enc, dimensao=8, cabecas_v5=True)
    modelo.train()
    lim = LimiaresNLU(bio=0.5, decisao=0.25, dependencia=0.5, margem_dependencia=0.0)
    entradas = [
        EntradaNLU(pergunta="Óbito em SP", historico=[]),
        EntradaNLU(pergunta="Casos em Mossoró 2024", historico=["Em 2023"]),
        EntradaNLU(pergunta="Texto grande demais", historico=["a b c d"]),
    ]
    toks = [
        preparar_entrada(entradas[0], TokenizerFalso(), limite=16, orcamento_tokens=50),
        preparar_entrada(entradas[1], TokenizerFalso(), limite=16, orcamento_tokens=50),
        preparar_entrada(entradas[2], TokenizerFalso(), limite=16, orcamento_tokens=1),
    ]

    lote = inferir_lote_preparado(modelo, entradas, toks, lim, decodificacao_dag=True, tamanho_lote=8)
    assert enc.chamadas == 1
    assert modelo.training is True
    assert len(lote) == 3
    assert lote[2][0].esclarecimento is not None
    assert lote[2][1] is None

    unitarios = [inferir_preparado(modelo, e, t, lim, decodificacao_dag=True) for e, t in zip(entradas[:2], toks[:2], strict=True)]
    for (pred_l, _, sp_l), (pred_u, _, sp_u) in zip(lote[:2], unitarios, strict=True):
        assert sp_l == sp_u
        assert pred_l.model_dump() == pred_u.model_dump()
