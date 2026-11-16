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


def test_criar_otimizador_nlu_separa_taxa_encoder_e_cabecas():
    from experiments.dataset_analitico.ciclo_nlu import criar_otimizador_nlu
    from experiments.dataset_analitico.modelo_nlu import ModeloNLU

    class EncoderComNorm(nn.Module):
        def __init__(self, dimensao=8):
            super().__init__()
            self.embedding = nn.Embedding(100, dimensao)
            self.proj = nn.Linear(dimensao, dimensao)
            self.norm = nn.LayerNorm(dimensao)

        def forward(self, input_ids, attention_mask):
            return (self.norm(self.proj(self.embedding(input_ids))),)

    modelo = ModeloNLU(EncoderComNorm(dimensao=8), dimensao=8)
    otimizador = criar_otimizador_nlu(
        modelo,
        {"taxa": 1e-4, "taxa_cabecas": 5e-4, "weight_decay": 0.01},
    )

    param_para_grupo = {}
    for grupo in otimizador.param_groups:
        for param in grupo["params"]:
            param_para_grupo[id(param)] = (grupo["lr"], grupo["weight_decay"])

    todos_params = list(modelo.named_parameters())
    assert len(param_para_grupo) == len(todos_params)
    assert param_para_grupo[id(modelo.encoder.proj.weight)] == (1e-4, 0.01)
    assert param_para_grupo[id(modelo.encoder.proj.bias)] == (1e-4, 0.0)
    assert param_para_grupo[id(modelo.encoder.norm.weight)] == (1e-4, 0.0)
    assert param_para_grupo[id(modelo.decisao.weight)] == (5e-4, 0.01)
    assert param_para_grupo[id(modelo.decisao.bias)] == (5e-4, 0.0)
    assert param_para_grupo[id(modelo.projecao_span[2].weight)] == (5e-4, 0.0)
    assert param_para_grupo[id(modelo.dependencia_bilinear.weight)] == (5e-4, 0.01)


def test_chave_selecao_epoca_prioriza_recall_e_f1_sobre_abstencao_total():
    from experiments.dataset_analitico.ciclo_nlu import _chave_selecao_epoca

    epoca_colapso = {
        "loss": 1.98,
        "spans": {"tp": 0, "fp": 0, "fn": 30, "precisao": 0.0, "recall": 0.0, "f1": 0.0},
        "cadeia_exata": {"acertos": 1, "total": 24, "taxa": 0.0417},
        "decisoes": {
            "executar": {"total": 12, "recall": 0.0},
            "clarificar": {"total": 5, "recall": 0.0},
            "fora_escopo": {"total": 6, "recall": 0.0},
            "nao_respondível": {"total": 7, "recall": 0.0},
        },
    }
    epoca_aprendeu = {
        "loss": 2.34,
        "spans": {"tp": 9, "fp": 9, "fn": 21, "precisao": 0.5, "recall": 0.3, "f1": 0.375},
        "cadeia_exata": {"acertos": 4, "total": 24, "taxa": 0.1667},
        "decisoes": {
            "executar": {"total": 12, "recall": 0.083},
            "clarificar": {"total": 5, "recall": 0.0},
            "fora_escopo": {"total": 6, "recall": 0.5},
            "nao_respondível": {"total": 7, "recall": 0.0},
        },
    }
    assert _chave_selecao_epoca(epoca_aprendeu) > _chave_selecao_epoca(epoca_colapso)


def test_chave_selecao_epoca_considera_f1_arestas_e_scheduler():
    from experiments.dataset_analitico.ciclo_nlu import _chave_selecao_epoca, criar_scheduler_nlu

    sem_arestas = {
        "loss": 1.0,
        "spans": {"f1": 0.8},
        "arestas": {"f1": 0.1},
        "cadeia_exata": {"taxa": 0.3},
        "decisoes": {"executar": {"total": 5, "recall": 0.8}},
    }
    com_arestas = {
        "loss": 1.2,
        "spans": {"f1": 0.8},
        "arestas": {"f1": 0.65},
        "cadeia_exata": {"taxa": 0.3},
        "decisoes": {"executar": {"total": 5, "recall": 0.8}},
    }
    assert _chave_selecao_epoca(com_arestas) > _chave_selecao_epoca(sem_arestas)

    param = nn.Parameter(torch.tensor(1.0))
    otimizador = torch.optim.AdamW([param], lr=1e-3)
    assert criar_scheduler_nlu(otimizador, {"epocas": 4, "acumulacao": 2}, 10) is None
    scheduler = criar_scheduler_nlu(
        otimizador,
        {"epocas": 4, "acumulacao": 2, "warmup_proporcao": 0.25, "decaimento_cosseno": True},
        10,
    )
    assert scheduler is not None
    lrs = []
    for _ in range(20):
        lrs.append(otimizador.param_groups[0]["lr"])
        otimizador.step()
        scheduler.step()
    assert lrs[0] < max(lrs)
    assert lrs[-1] < max(lrs)


def test_rng_cuda_ativo_consulta_apenas_dispositivo_do_modelo(monkeypatch):
    from experiments.dataset_analitico.ciclo_nlu import _estado_para_cpu, _rng_cuda_ativo

    chamadas = []

    def falhar_all():
        raise AssertionError("não deve chamar get_rng_state_all em ambiente multi-GPU")

    def get_single(indice):
        chamadas.append(indice)
        return torch.tensor([1, 2, 3], dtype=torch.uint8)

    monkeypatch.setattr(torch.cuda, "get_rng_state_all", falhar_all)
    monkeypatch.setattr(torch.cuda, "get_rng_state", get_single)

    assert _rng_cuda_ativo(torch.device("cpu")) is None
    rng = _rng_cuda_ativo(torch.device("cuda", 0))
    assert chamadas == [0]
    assert len(rng) == 1

    tensor_grad = torch.tensor([1.0, 2.0], requires_grad=True)
    copia = _estado_para_cpu({"peso": tensor_grad})
    assert copia["peso"].device.type == "cpu"
    assert not copia["peso"].requires_grad
    assert torch.equal(copia["peso"], tensor_grad.detach())


def test_ajustar_nlu_grava_status_incremental_e_respeita_prazo(tmp_path):
    import json
    import time
    from experiments.dataset_analitico.ciclo_nlu import ajustar_nlu
    from experiments.dataset_analitico.modelo_nlu import ModeloNLU
    from test_modelo_nlu import EncoderFalso

    ouro = anotacao([componente("a", "Óbito", 0, 5, decisao="executar")],
                    pergunta="Óbito em SP", historico=[])
    exemplo = montar_exemplo(ouro, TokenizerFalso(), limite=32, orcamento_tokens=100)
    encoder = EncoderFalso(dimensao=8)
    modelo = ModeloNLU(encoder=encoder, dimensao=8)
    config = {
        "epocas": 1,
        "taxa": 1e-4,
        "acumulacao": 1,
        "semente": 42,
        "candidatos_limiares": [
            {"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.1},
        ],
    }

    import pytest
    with pytest.raises(TimeoutError, match="tempo limite"):
        ajustar_nlu(
            modelo, [exemplo], [exemplo],
            config=config, saida=tmp_path / "expirado", hashes={"config": "x"},
            prazo_monotonic=time.monotonic() - 1.0,
        )

    progresso = []
    saida = tmp_path / "ok"
    ajustar_nlu(
        modelo, [exemplo], [exemplo],
        config=config, saida=saida, hashes={"config": "x"},
        ao_progresso=lambda etapa, dados: progresso.append((etapa, dados["etapa"])),
    )
    status = json.loads((saida / "status.json").read_text(encoding="utf-8"))
    assert status["etapa"] == "concluido"
    assert status["epoca"] == 1
    assert status["melhor_epoca"] == 1
    assert status["tempo_s"] >= 0
    assert (saida / "ultimo.pt").exists()
    assert (saida / "melhor.pt").exists()
    assert (saida / "metricas.json").exists()
    assert not list(saida.glob("*.tmp"))
    assert any(et == "treino" for et, _ in progresso)
    assert progresso[-1][0] == "concluido"
