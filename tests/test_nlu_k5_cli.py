"""Ciclo K5 offline: seleção interna não consome o dev de calibração."""
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.dataset_analitico import ciclo_nlu, treinar_nlu_cli
from epidemai.nlu.contrato_nlu_unificado import decisoes_para_versao


def test_config_classes_k5_ordem_obrigatoria():
    config = {"versao_contrato": "2.0.0", "pesos_classes_decisao": [1.] * 5}
    with pytest.raises(ValueError, match="classes_decisao"):
        treinar_nlu_cli._validar_pesos_e_flags_config(config)
    config["classes_decisao"] = list(decisoes_para_versao("2.0.0"))
    treinar_nlu_cli._validar_pesos_e_flags_config(config)
    config["classes_decisao"].reverse()
    with pytest.raises(ValueError, match="canônica"):
        treinar_nlu_cli._validar_pesos_e_flags_config(config)


def test_separacao_calibracao_familias_e_ids():
    def manifesto(id_, familia):
        return {"arquivos": [{"ids": [id_], "familias": [familia]}]}
    manifestos = {"treino": manifesto("a", "fa"), "desenvolvimento": manifesto("b", "fb"),
                  "dev_calibracao": manifesto("c", "fc")}
    treinar_nlu_cli._validar_separacao_manifestos(manifestos)
    manifestos["dev_calibracao"] = manifesto("c", "fb")
    with pytest.raises(ValueError, match="família"):
        treinar_nlu_cli._validar_separacao_manifestos(manifestos)
    manifestos["dev_calibracao"] = manifesto("a", "fc")
    with pytest.raises(ValueError, match="ID"):
        treinar_nlu_cli._validar_separacao_manifestos(manifestos)


def test_metadata_consumidor_aceita_candidatos_distintos_e_rejeita_semantica():
    from experiments.dataset_analitico.avaliar_nlu_cli import _validar_metadata_consumidor
    config = {"versao_contrato": "2.0.0", "classes_decisao": list(decisoes_para_versao("2.0.0")),
              "revisao": "r", "candidatos_limiares": [1, 2]}
    checkpoint = {"config": {**config, "candidatos_limiares": [1]},
                  "modelo": {"decisao.weight": torch.zeros(5, 8), "decisao.bias": torch.zeros(5)}}
    _validar_metadata_consumidor(checkpoint, config)
    checkpoint["config"]["classes_decisao"] = list(reversed(config["classes_decisao"]))
    with pytest.raises(ValueError, match="classes"):
        _validar_metadata_consumidor(checkpoint, config)


def test_metadata_k4_localizador_nao_define_arquitetura():
    from experiments.dataset_analitico.avaliar_nlu_cli import _validar_metadata_consumidor
    config = {"modelo": "org/encoder", "revisao": "mesmo-commit",
              "cabecas_v5": True, "cabecas_v6": True, "usar_crf": True}
    checkpoint = {"config": {**config, "modelo": "/local/snapshot/encoder"},
                  "modelo": {"decisao.weight": torch.zeros(4, 8), "decisao.bias": torch.zeros(4)}}
    assert _validar_metadata_consumidor(checkpoint, config) == "1.0.0"
    checkpoint["config"]["revisao"] = "outro-commit"
    with pytest.raises(ValueError, match="revisao"):
        _validar_metadata_consumidor(checkpoint, config)
    checkpoint["config"]["revisao"] = config["revisao"]
    checkpoint["config"]["cabecas_v6"] = False
    with pytest.raises(ValueError, match="arquitetura"):
        _validar_metadata_consumidor(checkpoint, config)


def test_contador_k5_doc_e_pergunta_estrita():
    from test_contrato_nlu_unificado import anotacao, componente
    ouro = anotacao([componente("a", "Óbito", 0, 5)], pergunta="Óbito", historico=[])
    dados = ouro.model_dump()
    dados["versao"] = "2.0.0"
    ouro = type(ouro).model_validate(dados)
    dados["componentes"][0]["decisao"] = "documental"
    previsto = type(ouro).model_validate(dados)
    assert ciclo_nlu._contar_desbloqueios_indevidos(ouro, previsto) == 1


def test_calibracao_limiares_k5_prioriza_estrito(monkeypatch):
    from epidemai.nlu.decodificacao_nlu import LimiaresNLU
    candidatos = [LimiaresNLU(bio=.5, decisao=d, dependencia=.5, margem_dependencia=.1)
                  for d in (.5, .6)]
    def avaliar(modelo, exemplos, limiar, **kw):
        return {"execucoes_indevidas": int(limiar.decisao == .5),
                "execucoes_indevidas_operacionais": int(limiar.decisao == .6),
                "cadeia_exata": {"taxa": 1.}, "cobertura": 1.}
    monkeypatch.setattr(ciclo_nlu, "avaliar_desenvolvimento", avaliar)
    escolhido, _ = ciclo_nlu._calibrar_limiares_cacheado(
        SimpleNamespace(versao_contrato="2.0.0"), [], candidatos,
        kwargs_dev={}, prazo_monotonic=None, ao_progresso=None)
    assert escolhido == candidatos[1]


def test_epoca_k5_prioriza_indevidas_estritas():
    estrutura = {"spans": {"f1": .8}, "arestas": {"f1": .7},
                 "cadeia_exata": {"taxa": .6},
                 "decisoes": {"documental": {"total": 10, "recall": .8}}}
    bom = {**estrutura, "versao_contrato": "2.0.0", "execucoes_indevidas": 0, "loss": 2.}
    ruim = {**estrutura, "versao_contrato": "2.0.0", "execucoes_indevidas": 1, "loss": 1.}
    assert ciclo_nlu._chave_selecao_epoca(bom) > ciclo_nlu._chave_selecao_epoca(ruim)


def test_epoca_k5_nao_promove_abstencao_total_por_risco_zero():
    boa = {"versao_contrato": "2.0.0", "execucoes_indevidas": 1, "loss": 2.,
           "spans": {"f1": .8}, "arestas": {"f1": .7}, "cadeia_exata": {"taxa": .6},
           "decisoes": {"documental": {"total": 10, "recall": .8}}}
    abstencao = {"versao_contrato": "2.0.0", "execucoes_indevidas": 0, "loss": 1.,
                "spans": {"f1": 0.}, "arestas": {"f1": 0.}, "cadeia_exata": {"taxa": 0.},
                "decisoes": {"documental": {"total": 10, "recall": 0.}}}
    assert ciclo_nlu._chave_selecao_epoca(boa) > ciclo_nlu._chave_selecao_epoca(abstencao)


def test_falha_tecnica_preserva_versao_k5():
    from experiments.dataset_analitico.avaliar_nlu_cli import _previsao_falha_tecnica
    from test_contrato_nlu_unificado import anotacao, componente
    ouro = anotacao([componente("a", "Óbito", 0, 5)], pergunta="Óbito", historico=[])
    ouro = type(ouro).model_validate({**ouro.model_dump(), "versao": "2.0.0"})
    previsto = _previsao_falha_tecnica(ouro)
    assert previsto.versao == "2.0.0"
    assert previsto.componentes == []
    assert previsto.esclarecimento is not None


@pytest.mark.parametrize("elegivel", [True, False])
def test_cli_tiny_offline_selecao_calibracao_e_checkpoint(tmp_path, monkeypatch, elegivel):
    from experiments.dataset_analitico import treino_nlu

    class Modelo(torch.nn.Module):
        versao_contrato = "2.0.0"
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(0.))
    modelo = Modelo()
    lotes = {p: [SimpleNamespace(id=p, familia_id=p, versao="2.0.0")]
             for p in ("treino", "desenvolvimento", "dev_calibracao")}
    config = {"modelo": "fake", "revisao": "offline", "versao_contrato": "2.0.0",
              "classes_decisao": list(decisoes_para_versao("2.0.0")), "epocas": 1,
              "taxa": .001, "acumulacao": 1, "semente": 0, "limite": 16,
              "orcamento_tokens": 100, "candidatos_limiares": [
                  {"bio": .5, "decisao": .5, "dependencia": .5, "margem_dependencia": .1}]}
    hashes = {"config": "cfg", "manifesto_dev": "interno", "manifesto_dev_calibracao": "cal"}
    vistos = []
    def avaliar(modelo, exemplos, limiares, **kwargs):
        vistos.append(exemplos[0]["ouro"].id)
        return {"loss": 1., "execucoes_indevidas": 0, "cobertura": 1.,
                "cadeia_exata": {"taxa": 1.}, "spans": {"f1": 1.}, "decisoes": {}}
    monkeypatch.setattr(ciclo_nlu, "avaliar_desenvolvimento", avaliar)
    monkeypatch.setattr(ciclo_nlu, "treinar_epoca_nlu", lambda *a, **kw: 0.)
    monkeypatch.setattr(treino_nlu, "montar_exemplo", lambda ouro, *a, **kw: {"ouro": ouro, "tokens": {}})
    for lote in lotes.values():
        lote[0].entrada = object()
    monkeypatch.setattr(ciclo_nlu, "inferir_preparado", lambda *a, **kw: (object(), None, []))
    from experiments.dataset_analitico import avaliacao_nlu_unificado as aval
    monkeypatch.setattr(aval, "calibrar_politica_seletiva", lambda *a, **kw: {
        "criterios_atendidos": elegivel,
        "politica_selecionada": {"limiar_confianca": .5} if elegivel else None,
        "resumo_selecionado": {"aceitos": 1} if elegivel else None})
    import epidemai.nlu.modelo_nlu as runtime
    monkeypatch.setattr(runtime, "ModeloNLU", lambda *a, **kw: modelo)
    resumo = {"config": config, "saida": str(tmp_path / "saida"), "hashes": hashes,
              "_anotacoes": lotes, "autoriza_gpu": False}
    encoder = SimpleNamespace(config=SimpleNamespace(hidden_size=8))
    if not elegivel:
        with pytest.raises(ValueError, match="sem política elegível"):
            treinar_nlu_cli._treinar(resumo, carregador=lambda c: (object(), encoder))
        checkpoint = torch.load(tmp_path / "saida" / "melhor.pt", weights_only=True)
        assert "politica_seletiva" not in checkpoint
        assert "origem_limiares" not in checkpoint
        assert (tmp_path / "saida" / "calibracao_reprovada.json").exists()
        reprovada = json.loads((tmp_path / "saida" / "calibracao_reprovada.json").read_text(encoding="utf-8"))
        assert reprovada["melhor_epoca"] == 1
        assert "limiares_calibrados" in reprovada
        assert isinstance(reprovada["calibracao_limiares"], list) and len(reprovada["calibracao_limiares"]) == 1
        assert isinstance(reprovada["historico"], list) and len(reprovada["historico"]) == 1
        return
    relatorio = treinar_nlu_cli._treinar(resumo, carregador=lambda c: (object(), encoder))
    assert vistos == ["desenvolvimento", "dev_calibracao"]
    checkpoint = torch.load(tmp_path / "saida" / "melhor.pt", weights_only=True)
    assert checkpoint["classes_decisao"] == config["classes_decisao"]
    assert checkpoint["versao_contrato"] == "2.0.0"
    assert checkpoint["revisao_tokenizer"] == "offline"
    assert checkpoint["origem_limiares_epoca"]["hash"] == "interno"
    assert checkpoint["origem_limiares"]["hash"] == "cal"
    assert checkpoint["origem_limiares"]["config"] == "cfg"
    assert checkpoint["politica_seletiva"]["limiar_confianca"] == .5
    assert relatorio["melhor_epoca"] == 1


def test_tiny_k5_integrado_treino_decoder_calibrador_reais(tmp_path):
    from torch import nn
    from epidemai.nlu.modelo_nlu import ModeloNLU
    from epidemai.nlu.inferencia_nlu import inferir_preparado
    from epidemai.nlu.decodificacao_nlu import LimiaresNLU
    from experiments.dataset_analitico.treino_nlu import montar_exemplo
    from test_contrato_nlu_unificado import anotacao, componente
    from test_tokens_nlu import TokenizerFalso

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(1100, 8)

        def forward(self, input_ids, attention_mask):
            return (self.embedding(input_ids),)

    torch.manual_seed(17)
    modelo = ModeloNLU(Encoder(), dimensao=8, versao_contrato="2.0.0")
    with torch.no_grad():
        modelo.bio.weight.zero_()
        modelo.bio.bias.copy_(torch.tensor([0., 6., 0.]))
        modelo.decisao.weight.zero_()
        modelo.decisao.bias.copy_(torch.tensor([0., 0., 0., 0., 6.]))
    tokenizer = TokenizerFalso()
    exemplos = []
    for papel in ("treino", "interno", "calibracao"):
        ref = anotacao([componente("a", "Óbito", 0, 5)], pergunta="Óbito", historico=[])
        dados = ref.model_dump()
        dados.update(versao="2.0.0", id=papel, familia_id=f"familia-{papel}")
        dados["componentes"][0]["decisao"] = "documental"
        exemplos.append(montar_exemplo(type(ref).model_validate(dados), tokenizer,
                                      limite=16, orcamento_tokens=100))
    antes = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
    limiares = LimiaresNLU(bio=.5, decisao=.5, dependencia=.5, margem_dependencia=.1)
    config = {"versao_contrato": "2.0.0", "classes_decisao": list(modelo.classes_decisao),
              "modelo": "encoder-falso", "revisao": "offline", "epocas": 1,
              "acumulacao": 1, "taxa": .001, "semente": 17,
              "candidatos_limiares": [limiares.model_dump()]}
    hashes = {"config": "cfg-integrado", "manifesto_dev": "interno-integrado",
              "manifesto_dev_calibracao": "cal-integrado"}
    relatorio = ciclo_nlu.ajustar_nlu(
        modelo, [exemplos[0]], [exemplos[1]], dev_calibracao=[exemplos[2]],
        config=config, hashes=hashes, saida=tmp_path / "integrado")
    assert any(not torch.equal(antes[k], v) for k, v in modelo.state_dict().items())
    previsto, saidas, _ = inferir_preparado(
        modelo, exemplos[2]["ouro"].entrada, exemplos[2]["tokens"], limiares)
    assert saidas["decisoes"].shape == (1, 5)
    assert previsto.versao == "2.0.0"
    assert [c.decisao for c in previsto.componentes] == ["documental"]
    checkpoint = torch.load(tmp_path / "integrado" / "melhor.pt", weights_only=True)
    assert checkpoint["origem_limiares_epoca"]["hash"] == "interno-integrado"
    assert checkpoint["origem_limiares"]["hash"] == "cal-integrado"
    assert checkpoint["config"]["classes_decisao"][-1] == "documental"
    assert checkpoint["calibracao_seletiva"]["criterios_atendidos"] is True
    assert relatorio["historico"][0]["loss_treino"] > 0.
