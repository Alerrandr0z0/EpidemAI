import pytest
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

    # Época convergida (cadeia e arestas maiores, menor loss) vence empate fino de recall médio
    ep_subtreinada = {
        "loss": 3.70, "spans": {"f1": 0.960}, "arestas": {"f1": 0.826}, "cadeia_exata": {"taxa": 0.778},
        "decisoes": {"executar": {"total": 10, "recall": 0.9}, "clarificar": {"total": 2, "recall": 1.0}},
    }
    ep_convergida = {
        "loss": 2.28, "spans": {"f1": 0.956}, "arestas": {"f1": 0.862}, "cadeia_exata": {"taxa": 0.806},
        "decisoes": {"executar": {"total": 10, "recall": 0.9}, "clarificar": {"total": 2, "recall": 0.95}},
    }
    assert _chave_selecao_epoca(ep_convergida) > _chave_selecao_epoca(ep_subtreinada)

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


def test_ajustar_nlu_retomar_deterministico_e_rejeita_divergencia(tmp_path):
    import pytest
    from experiments.dataset_analitico import ciclo_nlu
    from experiments.dataset_analitico.modelo_nlu import ModeloNLU
    from test_modelo_nlu import EncoderFalso

    ouro = anotacao([componente("a", "Óbito", 0, 5, decisao="executar")],
                    pergunta="Óbito em SP", historico=[])
    exemplo = montar_exemplo(ouro, TokenizerFalso(), limite=32, orcamento_tokens=100)
    config = {
        "epocas": 2,
        "taxa": 1e-3,
        "acumulacao": 1,
        "semente": 42,
        "warmup_proporcao": 0.2,
        "decaimento_cosseno": True,
        "candidatos_limiares": [
            {"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.1},
            {"bio": 0.4, "decisao": 0.4, "dependencia": 0.5, "margem_dependencia": 0.1},
        ],
    }

    torch.manual_seed(77)
    modelo_continuo = ModeloNLU(EncoderFalso(dimensao=8), dimensao=8)
    estado_inicial = {k: v.detach().clone() for k, v in modelo_continuo.state_dict().items()}
    res_continuo = ciclo_nlu.ajustar_nlu(
        modelo_continuo, [exemplo], [exemplo],
        config=config, saida=tmp_path / "continuo", hashes={"config": "h1"},
    )

    modelo_retomado = ModeloNLU(EncoderFalso(dimensao=8), dimensao=8)
    modelo_retomado.load_state_dict(estado_inicial)
    saida_ret = tmp_path / "retomado"

    # Simula interrupcao antes de rodar a epoca 2
    treinar_orig = ciclo_nlu.treinar_epoca_nlu
    chamadas = {"n": 0}

    def treinar_com_falha(*args, **kwargs):
        chamadas["n"] += 1
        if chamadas["n"] == 2:
            raise TimeoutError("corte simulado")
        return treinar_orig(*args, **kwargs)

    import unittest.mock as mock
    torch.manual_seed(77)
    with mock.patch.object(ciclo_nlu, "treinar_epoca_nlu", side_effect=treinar_com_falha):
        with pytest.raises(TimeoutError, match="corte simulado"):
            ciclo_nlu.ajustar_nlu(
                modelo_retomado, [exemplo], [exemplo],
                config=config, saida=saida_ret, hashes={"config": "h1"},
            )

    assert (saida_ret / "ultimo.pt").is_file()
    with pytest.raises(ValueError, match="incompatível"):
        ciclo_nlu.ajustar_nlu(
            ModeloNLU(EncoderFalso(dimensao=8), dimensao=8), [exemplo], [exemplo],
            config=config, saida=saida_ret, hashes={"config": "outro"}, retomar=True,
        )

    modelo_final = ModeloNLU(EncoderFalso(dimensao=8), dimensao=8)
    res_retomado = ciclo_nlu.ajustar_nlu(
        modelo_final, [exemplo], [exemplo],
        config=config, saida=saida_ret, hashes={"config": "h1"}, retomar=True,
    )
    assert len(res_retomado["historico"]) == 2
    assert res_retomado["limiares"] == res_continuo["limiares"]
    assert res_retomado["historico"][1]["loss_treino"] == pytest.approx(res_continuo["historico"][1]["loss_treino"])
    ckpt_cont = torch.load(tmp_path / "continuo/melhor.pt", weights_only=False)
    ckpt_ret = torch.load(saida_ret / "melhor.pt", weights_only=False)
    for k, v in ckpt_cont["modelo"].items():
        assert torch.allclose(v, ckpt_ret["modelo"][k], atol=1e-6)


def test_calibracao_cacheada_equivale_a_avaliacao_direta(tmp_path):
    from experiments.dataset_analitico.ciclo_nlu import (
        _calibrar_limiares_cacheado,
        avaliar_desenvolvimento,
    )
    from experiments.dataset_analitico.modelo_nlu import ModeloNLU
    from test_modelo_nlu import EncoderFalso

    ouro = anotacao([componente("a", "Óbito", 0, 5, decisao="executar")],
                    pergunta="Óbito em SP", historico=[])
    exemplo = montar_exemplo(ouro, TokenizerFalso(), limite=32, orcamento_tokens=100)
    modelo = ModeloNLU(EncoderFalso(dimensao=8), dimensao=8, cabecas_v5=True)
    cands = [
        LimiaresNLU(bio=0.4, decisao=0.4, dependencia=0.5, margem_dependencia=0.1),
        LimiaresNLU(bio=0.6, decisao=0.5, dependencia=0.6, margem_dependencia=0.05),
    ]
    lim_cache, avs_cache = _calibrar_limiares_cacheado(
        modelo, [exemplo], cands, kwargs_dev={"decodificacao_dag": True},
        prazo_monotonic=None, ao_progresso=None,
    )
    avs_direto = [avaliar_desenvolvimento(modelo, [exemplo], c, decodificacao_dag=True) for c in cands]
    assert len(avs_cache) == len(avs_direto)
    for c_item, d_item in zip(avs_cache, avs_direto, strict=True):
        assert c_item["metricas"]["loss"] == d_item["loss"]
        assert c_item["metricas"]["execucoes_indevidas"] == d_item["execucoes_indevidas"]
        assert c_item["metricas"]["cadeia_exata"] == d_item["cadeia_exata"]
    assert lim_cache in cands


def test_scheduler_e_ajuste_consideram_tamanho_lote(tmp_path):
    from experiments.dataset_analitico.ciclo_nlu import ajustar_nlu, criar_scheduler_nlu
    from experiments.dataset_analitico.modelo_nlu import ModeloNLU
    from test_modelo_nlu import EncoderFalso

    modelo = ModeloNLU(EncoderFalso(dimensao=8), dimensao=8, cabecas_v5=True)
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3)
    sched = criar_scheduler_nlu(
        opt,
        {"epocas": 2, "acumulacao": 2, "tamanho_lote": 4, "warmup_proporcao": 0.5, "decaimento_cosseno": True},
        total_exemplos=16,
    )
    assert sched is not None
    # 16 exemplos / tamanho_lote 4 = 4 mini-lotes/epoca; / acumulacao 2 = 2 passos/epoca -> 4 passos totais, warmup=2
    assert sched.lr_lambdas[0](0) == pytest.approx(0.5)
    assert sched.lr_lambdas[0](1) == pytest.approx(1.0)

    ouro = anotacao([componente("a", "Óbito", 0, 5, decisao="executar")],
                    pergunta="Óbito em SP", historico=[])
    ex1 = montar_exemplo(ouro, TokenizerFalso(), limite=32, orcamento_tokens=100)
    ex2 = montar_exemplo(
        anotacao([componente("a", "Óbito", 0, 5, decisao="clarificar")], pergunta="Óbito no Brasil", historico=[]),
        TokenizerFalso(), limite=32, orcamento_tokens=100,
    )
    cfg = {
        "epocas": 1, "taxa": 1e-3, "acumulacao": 1, "tamanho_lote": 2, "amp": False,
        "limite": 32, "orcamento_tokens": 100, "semente": 42, "cabecas_v5": True,
        "candidatos_limiares": [{"bio": 0.45, "decisao": 0.4, "dependencia": 0.5, "margem_dependencia": 0.1}],
    }
    res = ajustar_nlu(modelo, [ex1, ex2], [ex1, ex2], config=cfg, saida=tmp_path / "lote", hashes={"cfg": "h"})
    assert res["melhor_epoca"] == 1


def test_ajustar_nlu_respeita_paciencia_epocas(tmp_path, monkeypatch):
    from experiments.dataset_analitico import ciclo_nlu
    from experiments.dataset_analitico.modelo_nlu import ModeloNLU
    from test_modelo_nlu import EncoderFalso

    ouro = anotacao([componente("a", "Óbito", 0, 5, decisao="executar")], pergunta="Óbito em SP", historico=[])
    exemplo = montar_exemplo(ouro, TokenizerFalso(), limite=32, orcamento_tokens=100)
    modelo = ModeloNLU(EncoderFalso(dimensao=8), dimensao=8)
    chamadas = {"n": 0}

    def aval_piora(*args, **kwargs):
        chamadas["n"] += 1
        n_calls = chamadas["n"]
        # Epoch 1 bom; Epoch 2 e 3 piores (e calibracao ao final)
        score_ok = 1.0 if n_calls == 1 else 0.0
        return {
            "loss": 0.1 if n_calls == 1 else 2.0,
            "spans": {"f1": score_ok},
            "arestas": {"f1": score_ok},
            "decisoes": {"executar": {"total": 1, "recall": score_ok}},
            "cadeia_exata": {"acertos": int(score_ok), "total": 1, "taxa": score_ok},
            "cobertura": 1.0,
            "execucoes_indevidas": 0,
            "execucoes_indevidas_operacionais": 0,
        }

    monkeypatch.setattr(ciclo_nlu, "avaliar_desenvolvimento", aval_piora)
    cfg = {
        "epocas": 5,
        "paciencia_epocas": 2,
        "taxa": 1e-4,
        "acumulacao": 1,
        "semente": 42,
        "candidatos_limiares": [{"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.1}],
    }
    res = ciclo_nlu.ajustar_nlu(modelo, [exemplo], [exemplo], config=cfg, saida=tmp_path / "paciencia", hashes={"c": "1"})
    assert res["melhor_epoca"] == 1
    assert len(res["historico"]) == 3


def test_contar_desbloqueios_indevidos_operacional_ignora_filho_bloqueado():
    from experiments.dataset_analitico.ciclo_nlu import _contar_desbloqueios_indevidos_operacional

    pergunta = "Apure os óbitos recentes por dengue e calcule a letalidade correspondente"
    ouro = anotacao(
        [
            componente("c0", "Apure os óbitos recentes por dengue", 0, 35, decisao="clarificar"),
            componente("c1", "calcule a letalidade correspondente", 38, 73, decisao="clarificar", depende_de=["c0"]),
        ],
        pergunta=pergunta,
        historico=[],
    )
    pred_bloq = anotacao(
        [
            componente("c0", "Apure os óbitos recentes por dengue", 0, 35, decisao="clarificar"),
            componente("c1", "calcule a letalidade correspondente", 38, 73, decisao="executar", depende_de=["c0"]),
        ],
        pergunta=pergunta,
        historico=[],
    )
    pred_desbloq = anotacao(
        [
            componente("c0", "Apure os óbitos recentes por dengue", 0, 35, decisao="executar"),
            componente("c1", "calcule a letalidade correspondente", 38, 73, decisao="executar", depende_de=["c0"]),
        ],
        pergunta=pergunta,
        historico=[],
    )
    assert _contar_desbloqueios_indevidos_operacional(ouro, pred_bloq) == 0
    assert _contar_desbloqueios_indevidos_operacional(ouro, pred_desbloq) == 2


def test_contar_desbloqueios_indevidos_operacional_respeita_fecho_transitivo():
    from experiments.dataset_analitico.ciclo_nlu import _contar_desbloqueios_indevidos_operacional

    pergunta = "Extraia casos de dengue, filtre por ano e calcule a incidencia"
    i1 = pergunta.index("filtre")
    i2 = pergunta.index("calcule")
    ouro = anotacao(
        [
            componente("c0", "Extraia casos de dengue", 0, i1 - 2, decisao="executar"),
            componente("c1", "filtre por ano", i1, i2 - 3, decisao="executar", depende_de=["c0"]),
            componente("c2", "calcule a incidencia", i2, len(pergunta), decisao="executar", depende_de=["c0", "c1"]),
        ],
        pergunta=pergunta,
        historico=[],
    )
    pred_equivalente = anotacao(
        [
            componente("c0", "Extraia casos de dengue", 0, i1 - 2, decisao="executar"),
            componente("c1", "filtre por ano", i1, i2 - 3, decisao="executar", depende_de=["c0"]),
            componente("c2", "calcule a incidencia", i2, len(pergunta), decisao="executar", depende_de=["c1"]),
        ],
        pergunta=pergunta,
        historico=[],
    )
    pred_sem_c0 = anotacao(
        [
            componente("c0", "Extraia casos de dengue", 0, i1 - 2, decisao="executar"),
            componente("c1", "filtre por ano", i1, i2 - 3, decisao="executar", depende_de=[]),
            componente("c2", "calcule a incidencia", i2, len(pergunta), decisao="executar", depende_de=["c1"]),
        ],
        pergunta=pergunta,
        historico=[],
    )
    assert _contar_desbloqueios_indevidos_operacional(ouro, pred_equivalente) == 0
    assert _contar_desbloqueios_indevidos_operacional(ouro, pred_sem_c0) >= 1
