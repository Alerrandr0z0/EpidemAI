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
        {**cfg, "tamanho_lote": 0},
        {**cfg, "tamanho_lote": True},
        {**cfg, "amp": "sim"},
    ):
        try:
            validar_config(invalido)
        except ValueError:
            continue
        raise AssertionError(f"Esperava ValueError para {invalido}")


def test_codificar_lote_tokens_com_padding_dinamico_equivale_ao_unitario():
    torch.manual_seed(7)
    encoder = EncoderContado(dimensao=8)
    modelo = ModeloNLU(encoder=encoder, dimensao=8, cabecas_v5=True)
    modelo.eval()

    curto = _preparar(pergunta="um dois três", limite=16)
    longo = _preparar(pergunta="um dois três quatro cinco seis sete oito nove dez", limite=16)
    chaves = ("input_ids", "attention_mask", "ordem_global")

    ref_curto = modelo.codificar_tokens(**{k: curto[k] for k in chaves})
    ref_longo = modelo.codificar_tokens(**{k: longo[k] for k in chaves})
    assert encoder.chamadas == 2

    chamadas_antes = encoder.chamadas
    lote_out = modelo.codificar_lote_tokens([
        {k: curto[k] for k in chaves},
        {k: longo[k] for k in chaves},
    ])
    assert encoder.chamadas == chamadas_antes + 1
    assert len(lote_out) == 2

    for (est_lote, bio_lote), (est_ref, bio_ref) in zip(lote_out, (ref_curto, ref_longo), strict=True):
        assert est_lote.shape == est_ref.shape
        assert bio_lote.shape == bio_ref.shape
        assert torch.allclose(est_lote, est_ref, atol=1e-5)
        assert torch.allclose(bio_lote, bio_ref, atol=1e-5)

    assert modelo.codificar_lote_tokens([]) == []


def test_crf_linear_bio_log_marginais_proibe_transicoes_ilegais_e_tem_gradiente():
    from experiments.dataset_analitico.modelo_nlu import CRFLinealBIO

    crf = CRFLinealBIO()
    assert crf(torch.empty((0, 3))).shape == (0, 3)

    emissoes = torch.tensor([[0.1, 0.2, 8.0], [10.0, -10.0, -10.0], [0.0, 0.0, 6.0]], requires_grad=True)
    log_marg = crf(emissoes)
    assert log_marg.shape == (3, 3)
    assert torch.isfinite(log_marg).all()
    assert torch.allclose(torch.logsumexp(log_marg, dim=-1), torch.zeros(3), atol=1e-4)

    probs = torch.softmax(log_marg.detach(), dim=-1)
    assert float(probs[0, 2]) < 1e-3  # START -> I bloqueado
    assert float(probs[2, 2]) < 1e-3  # O -> I bloqueado apos O firme (10, -10, -10)

    log_marg_fp16 = crf(emissoes.detach().half().requires_grad_(True))
    assert log_marg_fp16.dtype == torch.float16
    assert torch.isfinite(log_marg_fp16).all()

    loss = -(log_marg[0, 1] + log_marg[1, 0])
    loss.backward()
    assert emissoes.grad is not None and torch.isfinite(emissoes.grad).all()
    assert crf.transicoes.grad is not None and crf.inicio.grad is not None and crf.fim.grad is not None


def test_cabecas_v6_usa_gap_esquerdo_crf_e_estabiliza_bilinear():
    import pytest

    torch.manual_seed(42)
    enc = EncoderContado(dimensao=16)
    modelo = ModeloNLU(enc, dimensao=16, cabecas_v6=True)
    assert modelo.cabecas_v5 is True and modelo.cabecas_v6 is True and modelo.usar_crf is True
    assert hasattr(modelo, "crf_bio") and hasattr(modelo, "emb_sem_gap")
    assert hasattr(modelo, "norm_dependente") and hasattr(modelo, "norm_prerequisito")
    modelo.eval()

    e1 = _preparar(pergunta="um dois ponteA quatro cinco seis sete", limite=16)
    e2 = _preparar(pergunta="um dois ponteB quatro cinco seis sete", limite=16)
    chaves = ("input_ids", "attention_mask", "ordem_global")

    out1 = modelo(**{k: e1[k] for k in chaves}, spans=[(0, 2), (3, 6)])
    out2 = modelo(**{k: e2[k] for k in chaves}, spans=[(0, 2), (3, 6)])
    # Alterar apenas o token do gap O entre spans altera dependencias e decisoes via _vetor_gap_esquerdo
    assert not torch.allclose(out1["dependencias"], out2["dependencias"])
    assert not torch.allclose(out1["decisoes"], out2["decisoes"])

    lote = modelo.codificar_lote_tokens([{k: e1[k] for k in chaves}, {k: e2[k] for k in chaves}])
    ref1 = modelo.codificar_tokens(**{k: e1[k] for k in chaves})
    assert torch.allclose(lote[0][0], ref1[0], atol=1e-5)
    assert torch.allclose(lote[0][1], ref1[1], atol=1e-5)

    modelo.train()
    out_t = modelo(**{k: e1[k] for k in chaves}, spans=[(0, 2), (3, 6)])
    sum(v.sum() for v in out_t.values()).backward()
    for p_nome in ("emb_sem_gap", "norm_dependente.weight", "norm_prerequisito.weight", "crf_bio.transicoes"):
        param = dict(modelo.named_parameters())[p_nome]
        assert param.grad is not None and torch.isfinite(param.grad).all()
    assert torch.isfinite(torch.tensor(float(out_t["dependencias"][0, 1])))
    assert out_t["bio"].shape[0] == pytest.approx(7)
