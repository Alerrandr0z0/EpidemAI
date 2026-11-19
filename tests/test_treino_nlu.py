import pytest
import torch
from torch import nn
from torch.nn import functional as F

from experiments.dataset_analitico.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
)
from experiments.dataset_analitico.decodificacao_nlu import LimiaresNLU, decodificar
from experiments.dataset_analitico.treino_nlu import (
    calibrar_limiares,
    montar_exemplo,
    perda_multitarefa,
    treinar_epoca_nlu,
)
from test_tokens_nlu import TokenizerEspacoInicial, TokenizerFalso

PERGUNTA = "Óbito em SP"


def anotacao() -> AnotacaoNLU:
    return AnotacaoNLU(
        versao="1.0.0", id="exemplo-1", familia_id="fam-1",
        entrada=EntradaNLU(pergunta=PERGUNTA, historico=[]),
        componentes=[
            ComponenteNLU(
                id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=5, texto="Óbito"),
                decisao="executar", depende_de=[],
            ),
            ComponenteNLU(
                id="c1", trecho=Trecho(fonte="pergunta", inicio=9, fim=11, texto="SP"),
                decisao="clarificar", depende_de=["c0"],
            ),
        ],
        esclarecimento=None,
    )


def test_perda_mascarada():
    bio = torch.tensor([[0.2, -0.3, 0.5], [3.0, 1.0, -2.0], [0.1, 0.7, -0.4]], requires_grad=True)
    decisoes = torch.tensor([[0.2, -0.1, 0.4, 0.0], [1.0, 0.2, -0.3, 0.1]], requires_grad=True)
    dependencias = torch.tensor([[0.0, 0.7], [-0.4, 0.0]], requires_grad=True)
    alvos = {
        "bio": torch.tensor([0, -100, 2]),
        "decisoes": torch.tensor([0, -100]),
        "dependencias": torch.tensor([[0.0, 1.0], [0.0, 0.0]]),
    }

    ce_bio = F.cross_entropy(bio, alvos["bio"], ignore_index=-100, reduction="none")
    ce_decisao = F.cross_entropy(decisoes, alvos["decisoes"], ignore_index=-100, reduction="none")
    bce = F.binary_cross_entropy_with_logits(dependencias, alvos["dependencias"], reduction="none")
    esperado_bio = ce_bio[torch.tensor([0, 2])].mean()
    esperado_decisao = ce_decisao[torch.tensor([0])].mean()
    esperado_dependencia = torch.stack([bce[0, 1], bce[1, 0]]).mean()

    perda = perda_multitarefa(
        {"bio": bio, "decisoes": decisoes, "dependencias": dependencias}, alvos,
    )
    assert perda.item() == pytest.approx((esperado_bio + esperado_decisao + esperado_dependencia).item())

    perda.backward()
    assert bio.grad is not None and decisoes.grad is not None and dependencias.grad is not None
    assert torch.isfinite(bio.grad).all()

    mascarado = perda_multitarefa(
        {"bio": torch.tensor([[0.2, -0.3, 0.5], [100.0, -100.0, 0.0], [0.1, 0.7, -0.4]]),
         "decisoes": torch.tensor([[0.2, -0.1, 0.4, 0.0], [1.0, 0.2, -0.3, 0.1]]),
         "dependencias": torch.tensor([[0.0, 0.7], [-0.4, 0.0]])},
        alvos,
    )
    assert mascarado.item() == pytest.approx(perda.item())


def test_perda_tudo_mascarado_zera_sem_nan():
    bio = torch.randn(2, 3, requires_grad=True)
    decisoes = torch.randn(1, 4, requires_grad=True)
    dependencias = torch.randn(1, 1, requires_grad=True)
    perda = perda_multitarefa(
        {"bio": bio, "decisoes": decisoes, "dependencias": dependencias},
        {"bio": torch.tensor([-100, -100]), "decisoes": torch.tensor([-100]),
         "dependencias": torch.tensor([[-100.0]])},
    )
    assert perda.item() == 0.0
    perda.backward()
    assert bio.grad is not None and torch.isfinite(bio.grad).all()


def test_perda_rejeita_formas_incompativeis():
    with pytest.raises(ValueError):
        perda_multitarefa(
            {"bio": torch.zeros(2, 3), "decisoes": torch.zeros(0, 4), "dependencias": torch.zeros(0, 0)},
            {"bio": torch.zeros(3, dtype=torch.long), "decisoes": torch.zeros(0, dtype=torch.long),
             "dependencias": torch.zeros(0, 0)},
        )


def test_montar_exemplo_alinhado():
    exemplo = montar_exemplo(anotacao(), TokenizerFalso(), limite=32, orcamento_tokens=200)

    assert exemplo["alvos"]["bio"].tolist() == [1, 0, 1]
    assert exemplo["alvos"]["decisoes"].tolist() == [0, 1]
    assert exemplo["alvos"]["dependencias"].tolist() == [[0.0, 0.0], [1.0, 0.0]]
    assert exemplo["spans"] == [(0, 1), (2, 3)]


def test_treino_e_decodificacao_preservam_spans_com_espaco_inicial():
    ouro = anotacao()
    exemplo = montar_exemplo(ouro, TokenizerEspacoInicial(), limite=32, orcamento_tokens=200)
    bio = torch.tensor([[-10., 10., -10.], [10., -10., -10.], [-10., 10., -10.]])
    decisoes = torch.tensor([[10., -10., -10., -10.], [-10., 10., -10., -10.]])
    dependencias = torch.tensor([[-10., -10.], [10., -10.]])
    previsto = decodificar(ouro.entrada, exemplo["tokens"],
                           {"bio": bio, "decisoes": decisoes, "dependencias": dependencias},
                           LimiaresNLU(bio=0.5, decisao=0.5, dependencia=0.5, margem_dependencia=0.1))
    assert [(c.trecho.inicio, c.trecho.fim, c.trecho.texto) for c in previsto.componentes] == [
        (0, 5, "Óbito"), (9, 11, "SP")
    ]
    assert previsto.componentes[1].depende_de == [previsto.componentes[0].id]


def test_montar_exemplo_rejeita_desalinhamento_e_excesso():
    desalinhada = anotacao().model_copy(update={"componentes": [
        ComponenteNLU(
            id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=4, texto="Óbit"),
            decisao="executar", depende_de=[],
        ),
    ]})
    with pytest.raises(ValueError):
        montar_exemplo(desalinhada, TokenizerFalso(), limite=32, orcamento_tokens=200)

    with pytest.raises(ValueError):
        montar_exemplo(anotacao(), TokenizerFalso(), limite=32, orcamento_tokens=2)


class ModeloFalso(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(0.5))

    def forward(self, input_ids, attention_mask, ordem_global, spans):
        escala = input_ids.float().mean()
        return {
            "bio": self.p * escala * torch.tensor([[1.0, 0.0, -1.0]]),
            "decisoes": self.p * escala * torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            "dependencias": self.p * escala * torch.zeros(1, 1),
        }


class OtimizadorFalso:
    def __init__(self, parametro):
        self.parametro = parametro
        self.param_groups = [{"params": [parametro]}]
        self.gradientes = []

    def zero_grad(self, set_to_none=True):
        if set_to_none:
            self.parametro.grad = None
        elif self.parametro.grad is not None:
            self.parametro.grad.zero_()

    def step(self):
        self.gradientes.append(self.parametro.grad.detach().item())


def exemplo(escala: float) -> dict:
    return {
        "input_ids": torch.tensor([[escala]]),
        "attention_mask": torch.ones(1, 1, dtype=torch.long),
        "ordem_global": torch.tensor([[0]]),
        "spans": [(0, 1)],
        "alvos": {
            "bio": torch.tensor([0]),
            "decisoes": torch.tensor([0]),
            "dependencias": torch.tensor([[0.0]]),
        },
    }


def gradiente_de(escala: float) -> float:
    modelo = ModeloFalso()
    saidas = modelo(**{k: v for k, v in exemplo(escala).items() if k in {"input_ids", "attention_mask", "ordem_global"}}, spans=[(0, 1)])
    perda = perda_multitarefa(saidas, exemplo(escala)["alvos"])
    perda.backward()
    return modelo.p.grad.item()


def test_acumulacao_resto():
    modelo = ModeloFalso()
    otimizador = OtimizadorFalso(modelo.p)
    exemplos = [exemplo(1.0), exemplo(2.0), exemplo(3.0)]

    treinar_epoca_nlu(modelo, exemplos, otimizador, acumulacao=2)

    g1, g2, g3 = (gradiente_de(escala) for escala in (1.0, 2.0, 3.0))
    assert otimizador.gradientes == pytest.approx([(g1 + g2) / 2, g3], rel=1e-6)


def test_calibracao_so_dev():
    candidatos = [
        LimiaresNLU(bio=0.1, decisao=0.5, dependencia=0.5, margem_dependencia=0.1),
        LimiaresNLU(bio=0.2, decisao=0.5, dependencia=0.5, margem_dependencia=0.1),
        LimiaresNLU(bio=0.3, decisao=0.5, dependencia=0.5, margem_dependencia=0.1),
        LimiaresNLU(bio=0.4, decisao=0.5, dependencia=0.5, margem_dependencia=0.1),
    ]
    metricas = {
        0.1: {"execucoes_indevidas": 1, "cadeia_exata": 1.0, "cobertura": 1.0},
        0.2: {"execucoes_indevidas": 0, "cadeia_exata": 0.8, "cobertura": 0.9},
        0.3: {"execucoes_indevidas": 0, "cadeia_exata": 0.9, "cobertura": 0.7},
        0.4: {"execucoes_indevidas": 0, "cadeia_exata": 0.9, "cobertura": 0.7},
    }

    escolhido = calibrar_limiares(candidatos, lambda candidato: metricas[candidato.bio])
    assert escolhido.bio == 0.3

    with pytest.raises(ValueError):
        calibrar_limiares([], lambda candidato: metricas[candidato.bio])


def test_treino_rejeita_exemplo_sem_supervisao():
    modelo = ModeloFalso()
    entrada = exemplo(1.)
    entrada["alvos"] = {"bio": torch.tensor([-100]), "decisoes": torch.tensor([-100]),
                        "dependencias": torch.tensor([[-100.]])}
    with pytest.raises(ValueError, match="supervis"):
        treinar_epoca_nlu(modelo, [entrada], OtimizadorFalso(modelo.p), acumulacao=1)


def test_montar_exemplo_revalida_texto_e_nao_normaliza():
    adulterada = anotacao().model_copy(update={"entrada": EntradaNLU(pergunta="Outro texto", historico=[])})
    with pytest.raises(ValueError):
        montar_exemplo(adulterada, TokenizerFalso(), limite=32, orcamento_tokens=200)


def test_perda_multitarefa_com_pesos_customizados_e_validacao():
    bio = torch.tensor([[0.2, -0.3, 0.5], [3.0, 1.0, -2.0]])
    decisoes = torch.tensor([[0.2, -0.1, 0.4, 0.0], [1.0, 0.2, -0.3, 0.1]])
    dependencias = torch.tensor([[0.0, 0.7], [-0.4, 0.0]])
    alvos = {
        "bio": torch.tensor([0, 2]),
        "decisoes": torch.tensor([0, 1]),
        "dependencias": torch.tensor([[0.0, 1.0], [0.0, 0.0]]),
    }

    termo_bio = F.cross_entropy(bio, alvos["bio"])
    termo_dec = F.cross_entropy(decisoes, alvos["decisoes"])
    bce = F.binary_cross_entropy_with_logits(dependencias, alvos["dependencias"], reduction="none")
    termo_dep = torch.stack([bce[0, 1], bce[1, 0]]).mean()

    pesos = {"bio": 2.0, "decisao": 0.5, "dependencia": 3.0}
    perda = perda_multitarefa(
        {"bio": bio, "decisoes": decisoes, "dependencias": dependencias},
        alvos,
        pesos=pesos,
    )
    esperado = 2.0 * termo_bio + 0.5 * termo_dec + 3.0 * termo_dep
    assert perda.item() == pytest.approx(esperado.item(), rel=1e-6)

    for invalido in (
        {"invalido": 1.0},
        {"bio": 0.0},
        {"bio": -1.0},
        {"bio": True},
        {"bio": float("nan")},
    ):
        with pytest.raises(ValueError, match="pesos"):
            perda_multitarefa(
                {"bio": bio, "decisoes": decisoes, "dependencias": dependencias},
                alvos,
                pesos=invalido,
            )


def test_treinar_epoca_com_jitter_spans_e_pesos():
    class ModeloRastreiaSpans(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.tensor(0.5))
            self.spans_vistos = []

        def forward(self, input_ids, attention_mask, ordem_global, spans):
            self.spans_vistos.append(list(spans))
            fator = float(spans[0][1] - spans[0][0])
            return {
                "bio": self.p * torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
                "decisoes": self.p * fator * torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                "dependencias": self.p * torch.zeros(1, 1),
            }

    anotacao_multi = AnotacaoNLU(
        versao="1.0.0",
        id="ex-jitter",
        familia_id="fam-jitter",
        entrada=EntradaNLU(pergunta="Óbito em SP", historico=[]),
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=8, texto="Óbito em"),
                decisao="executar",
                depende_de=[],
            ),
        ],
        esclarecimento=None,
    )
    ex = montar_exemplo(anotacao_multi, TokenizerFalso(), limite=32, orcamento_tokens=200)
    modelo = ModeloRastreiaSpans()
    otimizador = torch.optim.SGD(modelo.parameters(), lr=0.1)

    loss = treinar_epoca_nlu(
        modelo,
        [ex],
        otimizador,
        acumulacao=1,
        pesos_perda={"bio": 1.0, "decisao": 2.0, "dependencia": 0.5},
        jitter_spans=0.25,
        semente_jitter=42,
    )
    assert loss > 0.0
    assert len(modelo.spans_vistos) == 2
    assert modelo.spans_vistos[0] == [(0, 2)]
    assert modelo.spans_vistos[1] != [(0, 2)]
    assert 0 <= modelo.spans_vistos[1][0][0] < modelo.spans_vistos[1][0][1] <= 3

    for jitter_invalido in (-0.1, 1.0, True, float("nan")):
        with pytest.raises(ValueError, match="jitter_spans"):
            treinar_epoca_nlu(modelo, [ex], otimizador, jitter_spans=jitter_invalido)


def test_perda_multitarefa_aplica_pos_weight_pesos_decisao_e_smoothing():
    bio = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    decisoes = torch.tensor([[2.0, 0.5, 0.1, 0.1], [0.1, 2.0, 0.1, 0.1]])
    dependencias = torch.tensor([[0.0, -2.0], [2.0, 0.0]])
    alvos = {
        "bio": torch.tensor([0, 1]),
        "decisoes": torch.tensor([0, 1]),
        "dependencias": torch.tensor([[0.0, 1.0], [0.0, 0.0]]),
    }

    base = perda_multitarefa({"bio": bio, "decisoes": decisoes, "dependencias": dependencias}, alvos)
    com_pos_weight = perda_multitarefa(
        {"bio": bio, "decisoes": decisoes, "dependencias": dependencias},
        alvos,
        pos_weight_dependencia=4.0,
        pesos_classes_decisao=[1.0, 3.0, 1.0, 1.0],
        label_smoothing_decisao=0.1,
    )
    assert float(com_pos_weight) > float(base)

    with pytest.raises(ValueError, match="pos_weight_dependencia"):
        perda_multitarefa(
            {"bio": bio, "decisoes": decisoes, "dependencias": dependencias},
            alvos,
            pos_weight_dependencia=0.0,
        )
    with pytest.raises(ValueError, match="label_smoothing_decisao"):
        perda_multitarefa(
            {"bio": bio, "decisoes": decisoes, "dependencias": dependencias},
            alvos,
            label_smoothing_decisao=1.0,
        )
    with pytest.raises(ValueError, match="pesos_classes_decisao"):
        perda_multitarefa(
            {"bio": bio, "decisoes": decisoes, "dependencias": dependencias},
            alvos,
            pesos_classes_decisao=[1.0, 1.0],
        )


def test_treinar_epoca_com_clip_grad_norm_e_scheduler():
    class ModeloSimples(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.tensor(2.0))

        def forward(self, input_ids, attention_mask, ordem_global, spans):
            return {
                "bio": self.p * torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                "decisoes": self.p * torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                "dependencias": self.p * torch.zeros(1, 1),
            }

    anotacao_multi = AnotacaoNLU(
        versao="1.0.0",
        id="ex-clip",
        familia_id="fam-clip",
        entrada=EntradaNLU(pergunta="Óbito em SP", historico=[]),
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=8, texto="Óbito em"),
                decisao="executar",
                depende_de=[],
            ),
        ],
        esclarecimento=None,
    )
    ex = montar_exemplo(anotacao_multi, TokenizerFalso(), limite=32, orcamento_tokens=200)
    modelo = ModeloSimples()
    otimizador = torch.optim.SGD(modelo.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(otimizador, lambda passo: 0.5)

    loss = treinar_epoca_nlu(
        modelo,
        [ex],
        otimizador,
        acumulacao=1,
        clip_grad_norm=0.5,
        scheduler=scheduler,
        pos_weight_dependencia=2.0,
        label_smoothing_decisao=0.05,
    )
    assert loss > 0.0
    assert scheduler.last_epoch == 1


def test_alinhar_spans_previstos_e_treino_agendado():
    from experiments.dataset_analitico.modelo_nlu import ModeloNLU
    from experiments.dataset_analitico.treino_nlu import alinhar_alvos_spans_previstos

    # Ouro: [(0, 2), (2, 4)], previsto [(0, 2), (3, 5)] -> span 0 casa com ouro 0 (IoU=1.0),
    # span 1 sobrepoe ouro 1 em [3,4) (IoU = 1 / 3 < 0.5 -> mascarado -100!)
    alvos_ouro = {
        "bio": torch.tensor([1, 2, 1, 2, 0]),
        "decisoes": torch.tensor([0, 2]),
        "dependencias": torch.tensor([[0.0, 0.0], [1.0, 0.0]]),
    }
    alinhado = alinhar_alvos_spans_previstos(
        [(0, 2), (3, 5)], [(0, 2), (2, 4)], alvos_ouro,
    )
    assert (alinhado["bio"] == -100).all()
    assert alinhado["decisoes"].tolist() == [0, -100]
    assert alinhado["dependencias"].tolist() == [[-100.0, -100.0], [-100.0, -100.0]]

    # Quando ambos casam (IoU >= 0.5), preserva aresta direcionada
    alinhado_ok = alinhar_alvos_spans_previstos(
        [(2, 4), (0, 2)], [(0, 2), (2, 4)], alvos_ouro,
    )
    assert alinhado_ok["decisoes"].tolist() == [2, 0]
    assert alinhado_ok["dependencias"].tolist() == [[-100.0, 1.0], [0.0, -100.0]]

    # Integra com treinar_epoca_nlu(p_spans_previstos=0.5)
    class EncDummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(1000, 8)
        def forward(self, input_ids, attention_mask):
            return (self.emb(input_ids),)

    ex = montar_exemplo(anotacao(), TokenizerFalso(), limite=32, orcamento_tokens=200)
    modelo = ModeloNLU(EncDummy(), dimensao=8, cabecas_v5=True)
    opt = torch.optim.SGD(modelo.parameters(), lr=0.05)
    loss = treinar_epoca_nlu(
        modelo, [ex], opt, acumulacao=1, p_spans_previstos=1.0, semente_jitter=1,
    )
    assert loss > 0.0


def test_treinar_epoca_nlu_com_tamanho_lote_equivale_a_acumulacao():
    from experiments.dataset_analitico.modelo_nlu import ModeloNLU

    class EncLoteContado(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(1000, 8)
            self.chamadas = 0

        def forward(self, input_ids, attention_mask):
            self.chamadas += 1
            return (self.emb(input_ids),)

    ex1 = montar_exemplo(anotacao(), TokenizerFalso(), limite=32, orcamento_tokens=200)
    anot2_mod = AnotacaoNLU(
        versao="1.0.0",
        id="ex-lote-2",
        familia_id="fam-lote-2",
        entrada=EntradaNLU(pergunta="Internação em 2024", historico=[]),
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=10, texto="Internação"),
                decisao="executar",
                depende_de=[],
            )
        ],
        esclarecimento=None,
    )
    ex2 = montar_exemplo(anot2_mod, TokenizerFalso(), limite=32, orcamento_tokens=200)

    torch.manual_seed(11)
    enc_seq = EncLoteContado()
    m_seq = ModeloNLU(enc_seq, dimensao=8, cabecas_v5=False)
    opt_seq = torch.optim.SGD(m_seq.parameters(), lr=0.1)
    loss_seq = treinar_epoca_nlu(m_seq, [ex1, ex2], opt_seq, acumulacao=2, tamanho_lote=1)

    torch.manual_seed(11)
    enc_lote = EncLoteContado()
    m_lote = ModeloNLU(enc_lote, dimensao=8, cabecas_v5=False)
    opt_lote = torch.optim.SGD(m_lote.parameters(), lr=0.1)
    loss_lote = treinar_epoca_nlu(m_lote, [ex1, ex2], opt_lote, acumulacao=1, tamanho_lote=2)

    assert enc_seq.chamadas == 2
    assert enc_lote.chamadas == 1
    assert loss_lote == loss_seq or abs(loss_lote - loss_seq) < 1e-5
    for k in m_seq.state_dict():
        assert torch.allclose(m_seq.state_dict()[k], m_lote.state_dict()[k], atol=1e-5)

    with pytest.raises(ValueError, match="tamanho_lote"):
        treinar_epoca_nlu(m_lote, [ex1], opt_lote, tamanho_lote=0)
    with pytest.raises(ValueError, match="usar_amp"):
        treinar_epoca_nlu(m_lote, [ex1], opt_lote, usar_amp="sim")


def test_label_smoothing_dependencia_suaviza_alvos_e_valida_limites():
    bio = torch.tensor([[0.2, -0.3, 0.5], [3.0, 1.0, -2.0]])
    decisoes = torch.tensor([[0.5, -0.1, 0.2, 0.0], [-0.2, 0.8, 0.1, -0.3]])
    dependencias = torch.tensor([[0.0, 2.5], [-1.5, 0.0]], requires_grad=True)
    alvos = {
        "bio": torch.tensor([0, 2]),
        "decisoes": torch.tensor([0, 1]),
        "dependencias": torch.tensor([[0.0, 1.0], [0.0, 0.0]]),
    }

    eps = 0.1
    suave = alvos["dependencias"] * (1.0 - eps) + 0.5 * eps
    esperado = (
        F.cross_entropy(bio, alvos["bio"])
        + F.cross_entropy(decisoes, alvos["decisoes"])
        + torch.stack([
            F.binary_cross_entropy_with_logits(dependencias[0, 1], suave[0, 1]),
            F.binary_cross_entropy_with_logits(dependencias[1, 0], suave[1, 0]),
        ]).mean()
    )
    observado = perda_multitarefa(
        {"bio": bio, "decisoes": decisoes, "dependencias": dependencias},
        alvos,
        label_smoothing_dependencia=eps,
    )
    assert observado.item() == pytest.approx(esperado.item())
    observado.backward()
    assert dependencias.grad is not None and torch.isfinite(dependencias.grad).all()

    for ruim in (-0.01, 1.0, True, float("nan")):
        with pytest.raises(ValueError, match="label_smoothing_dependencia"):
            perda_multitarefa(
                {"bio": bio, "decisoes": decisoes, "dependencias": dependencias.detach()},
                alvos,
                label_smoothing_dependencia=ruim,
            )
