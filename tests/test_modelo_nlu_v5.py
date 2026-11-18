import torch
from torch import nn

from experiments.dataset_analitico.contrato_nlu_unificado import EntradaNLU
from experiments.dataset_analitico.decodificacao_nlu import LimiaresNLU
from experiments.dataset_analitico.inferencia_nlu import prever_entrada
from experiments.dataset_analitico.modelo_nlu import ModeloNLU
from experiments.dataset_analitico.pacote_kaggle_nlu import _CONFIG_OPCIONAL
from experiments.dataset_analitico.tokens_nlu import preparar_entrada
from experiments.dataset_analitico.treinar_nlu_cli import validar_config
from test_tokens_nlu import TokenizerFalso


class EncoderContado(nn.Module):
    def __init__(self, dimensao: int = 8):
        super().__init__()
        self.embedding = nn.Embedding(1000, dimensao)
        self.chamadas = 0

    def forward(self, input_ids, attention_mask):
        self.chamadas += 1
        return (self.embedding(input_ids),)


def _preparar(pergunta: str = "um dois três quatro cinco seis", limite: int = 16):
    return preparar_entrada(
        EntradaNLU(pergunta=pergunta, historico=[]),
        TokenizerFalso(),
        limite=limite,
        orcamento_tokens=100,
    )


def test_cabecas_v5_false_preserva_assinatura_e_saida_deterministica():
    torch.manual_seed(13)
    m_default = ModeloNLU(encoder=EncoderContado(dimensao=8), dimensao=8)
    torch.manual_seed(13)
    m_v4 = ModeloNLU(encoder=EncoderContado(dimensao=8), dimensao=8, cabecas_v5=False)
    assert not hasattr(m_default, "contexto_spans")
    assert set(m_default.state_dict()) == set(m_v4.state_dict())

    entrada = _preparar()
    m_default.eval()
    m_v4.eval()
    kwargs = {k: entrada[k] for k in ("input_ids", "attention_mask", "ordem_global")}
    out_def = m_default(**kwargs, spans=[(0, 2), (2, 4), (4, 6)])
    out_v4 = m_v4(**kwargs, spans=[(0, 2), (2, 4), (4, 6)])
    for chave in ("bio", "decisoes", "dependencias"):
        assert torch.allclose(out_def[chave], out_v4[chave])


def test_cabecas_v5_formas_gradientes_e_interacao_entre_spans():
    torch.manual_seed(29)
    encoder = EncoderContado(dimensao=16)
    modelo = ModeloNLU(encoder=encoder, dimensao=16, cabecas_v5=True)
    modelo.train()
    entrada = _preparar(pergunta="a b c d e f g h", limite=16)
    args = {k: entrada[k] for k in ("input_ids", "attention_mask", "ordem_global")}

    saidas = modelo(**args, spans=[(0, 2), (2, 4), (4, 6)])
    assert saidas["bio"].shape == (8, 3)
    assert saidas["decisoes"].shape == (3, 4)
    assert saidas["dependencias"].shape == (3, 3)
    assert (saidas["dependencias"].diagonal() < -1e8).all()

    perda = sum(v.sum() for v in saidas.values())
    perda.backward()
    assert modelo.emb_posicao_span.weight.grad is not None
    assert modelo.emb_distancia.weight.grad is not None
    assert modelo.dependencia_v5[0].weight.grad is not None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in modelo.contexto_spans.parameters())

    # Interação entre spans: adicionar um 3o span altera decisões dos 2 primeiros;
    # e distância relativa faz o par (1, 0) diferir de um par simétrico em distância (2, 1) ou reverso (0, 1).
    modelo.eval()
    dois = modelo(**args, spans=[(0, 2), (2, 4)])
    tres = modelo(**args, spans=[(0, 2), (2, 4), (4, 6)])
    assert not torch.allclose(dois["decisoes"], tres["decisoes"][:2])
    assert not torch.isclose(tres["dependencias"][1, 0], tres["dependencias"][0, 1])


def test_cabecas_v5_sem_spans_retorna_tensores_vazios():
    modelo = ModeloNLU(encoder=EncoderContado(dimensao=8), dimensao=8, cabecas_v5=True)
    entrada = _preparar()
    saidas = modelo(
        input_ids=entrada["input_ids"],
        attention_mask=entrada["attention_mask"],
        ordem_global=entrada["ordem_global"],
        spans=[],
    )
    assert saidas["decisoes"].shape == (0, 4)
    assert saidas["dependencias"].shape == (0, 0)


def test_codificar_tokens_e_prever_spans_evita_duplo_encoder_na_inferencia():
    class ModeloBIOControlado(ModeloNLU):
        def codificar_tokens(self, input_ids, attention_mask, ordem_global):
            estados, _ = super().codificar_tokens(input_ids, attention_mask, ordem_global)
            bio = estados.new_tensor([[-10., 10., -10.], [-10., -10., 10.], [10., -10., -10.]])
            return estados, bio

    encoder = EncoderContado(dimensao=8)
    modelo = ModeloBIOControlado(encoder=encoder, dimensao=8, cabecas_v5=True)
    modelo.eval()
    entrada = EntradaNLU(pergunta="Óbito em SP", historico=[])
    prev = prever_entrada(
        modelo,
        entrada,
        TokenizerFalso(),
        limite=16,
        orcamento_tokens=100,
        limiares=LimiaresNLU(bio=0.5, decisao=0.1, dependencia=0.5, margem_dependencia=0.0),
    )
    assert encoder.chamadas == 1
    assert len(prev.componentes) == 1


def test_config_v5_aceita_novos_campos_e_rejeita_invalidos():
    cfg = {
        "modelo": "Itau-Unibanco/NorBERTo-base",
        "revisao": "db73446f89c96044863ea05a39f680524b84bccb",
        "epocas": 10,
        "taxa": 3e-5,
        "acumulacao": 4,
        "limite": 512,
        "orcamento_tokens": 1024,
        "semente": 1337,
        "candidatos_limiares": [
            {"bio": 0.45, "decisao": 0.4, "dependencia": 0.5, "margem_dependencia": 0.05},
        ],
        "cabecas_v5": True,
        "decodificacao_dag": True,
        "p_spans_previstos": 0.4,
        "epoca_inicio_spans_previstos": 4,
    }
    validar_config(cfg)
    assert {"cabecas_v5", "decodificacao_dag", "p_spans_previstos", "epoca_inicio_spans_previstos"} <= _CONFIG_OPCIONAL

    for invalido in (
        {**cfg, "cabecas_v5": "sim"},
        {**cfg, "decodificacao_dag": 1},
        {**cfg, "p_spans_previstos": 1.2},
        {**cfg, "epoca_inicio_spans_previstos": 0},
    ):
        try:
            validar_config(invalido)
        except ValueError:
            continue
        raise AssertionError(f"Esperava ValueError para {invalido}")
