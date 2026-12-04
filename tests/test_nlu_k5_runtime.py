import pytest
import torch
from test_modelo_nlu import EncoderFalso, preparar

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, EntradaNLU, decisoes_para_versao
from epidemai.nlu.decodificacao_nlu import LimiaresNLU, decodificar, para_pedido_misto
from epidemai.nlu.modelo_nlu import ModeloNLU
from epidemai.nlu.servico import validar_config_contrato


def anotacao(versao="2.0.0"):
    return dict(versao=versao, id="a", familia_id="f",
                entrada=dict(pergunta="É dengue", historico=[]),
                componentes=[dict(id="c0", trecho=dict(fonte="pergunta", inicio=0,
                    fim=8, texto="É dengue"), decisao="documental", depende_de=[])],
                esclarecimento=None)


def test_contrato_versionado_unicode_e_revalidacao():
    assert decisoes_para_versao("2.0.0") == decisoes_para_versao("1.0.0") + ("documental",)
    assert AnotacaoNLU.model_validate(anotacao()).componentes[0].decisao == "documental"
    with pytest.raises(ValueError):
        AnotacaoNLU.model_validate(anotacao("1.0.0"))
    ruim = anotacao()
    ruim["componentes"][0]["trecho"]["fim"] = 9
    with pytest.raises(ValueError):
        AnotacaoNLU.model_validate(ruim)
    ruim = anotacao()
    ruim["componentes"][0]["depende_de"] = ["c0"]
    with pytest.raises(ValueError):
        AnotacaoNLU.model_validate(ruim)
    with pytest.raises(ValueError):
        decisoes_para_versao("3.0.0")
    with pytest.raises(ValueError, match="documental"):
        para_pedido_misto(AnotacaoNLU.model_validate(anotacao()))


@pytest.mark.parametrize("versao,k", [("1.0.0", 4), ("2.0.0", 5)])
def test_forward_tiny(versao, k):
    modelo = ModeloNLU(EncoderFalso(), 8, versao_contrato=versao, cabecas_v6=True)
    tok = preparar()
    saidas = modelo(**{c: tok[c] for c in ("input_ids", "attention_mask", "ordem_global")},
                    spans=[(0, 2)])
    assert saidas["decisoes"].shape == (1, k)
    saidas["decisoes"].sum().backward()
    assert modelo.decisao.weight.grad is not None
    assert modelo.usar_crf


@pytest.mark.parametrize("versao,k", [("1.0.0", 4), ("2.0.0", 5)])
def test_decoder_versao_e_mismatch(versao, k):
    entrada = EntradaNLU(pergunta="um", historico=[])
    tokens = preparar("um")
    lim = LimiaresNLU(bio=.5, decisao=.5, dependencia=.5, margem_dependencia=.05)
    saidas = dict(bio=torch.tensor([[-10., 10., -10.]]),
                  decisoes=torch.full((1, k), -10.), dependencias=torch.zeros(1, 1))
    saidas["decisoes"][0, k - 1] = 10.
    pred = decodificar(entrada, tokens, saidas, lim, versao_contrato=versao)
    assert pred.versao == versao
    assert pred.componentes[0].decisao == decisoes_para_versao(versao)[-1]
    saidas["decisoes"] = torch.zeros(1, 9)
    pred = decodificar(entrada, tokens, saidas, lim, versao_contrato=versao)
    assert pred.versao == versao
    assert pred.esclarecimento


def test_config_loader_sem_remap():
    estado = ModeloNLU(EncoderFalso(), 8, versao_contrato="2.0.0").state_dict()
    config = dict(versao_contrato="2.0.0", classes_decisao=list(decisoes_para_versao("2.0.0")),
                  revisao="a" * 40)
    assert validar_config_contrato(config, estado, "a" * 40) == "2.0.0"
    for alteracao in (
        dict(classes_decisao=list(reversed(config["classes_decisao"]))),
        dict(versao_contrato="1.0.0"),
        dict(versao_contrato="3.0.0"),
        dict(revisao="b" * 40),
    ):
        with pytest.raises(ValueError):
            validar_config_contrato(config | alteracao, estado, "a" * 40)
    with pytest.raises(ValueError):
        validar_config_contrato({}, estado, "a" * 40)


def test_k4_default_preserva_pesos_e_outputs():
    torch.manual_seed(123)
    antigo = ModeloNLU(EncoderFalso(), 8).eval()
    novo = ModeloNLU(EncoderFalso(), 8, versao_contrato="1.0.0").eval()
    novo.load_state_dict(antigo.state_dict(), strict=True)
    tok = preparar()
    args = {c: tok[c] for c in ("input_ids", "attention_mask", "ordem_global")}
    a, b = antigo(**args, spans=[(0, 2)]), novo(**args, spans=[(0, 2)])
    for chave in a:
        assert torch.equal(a[chave], b[chave])


def test_documental_margem_segura_dag():
    from epidemai.nlu.decodificacao_nlu import _decodificar_arestas_dag
    lim = LimiaresNLU(bio=.5, decisao=.5, dependencia=.5, margem_dependencia=.05)
    for classe in (0, 4):
        with pytest.raises(ValueError):
            _decodificar_arestas_dag(torch.tensor([[0., .5], [0., 0.]]), lim,
                                    decodificacao_dag=True, classes_decisao=[classe, 1])


def test_inferencia_propaga_versao_ate_fallback():
    from epidemai.nlu.inferencia_nlu import inferir_preparado
    modelo = ModeloNLU(EncoderFalso(), 8, versao_contrato="2.0.0")
    entrada = EntradaNLU(pergunta="um", historico=[])
    lim = LimiaresNLU(bio=.5, decisao=.5, dependencia=.5, margem_dependencia=.05)
    pred, _, _ = inferir_preparado(modelo, entrada, {"excesso": True}, lim)
    assert pred.versao == "2.0.0"
    assert pred.esclarecimento
    with pytest.raises(ValueError):
        inferir_preparado(modelo, entrada, {"excesso": True}, lim, versao_contrato="1.0.0")


def test_import_runtime_sem_rag_sql():
    import os
    import subprocess
    import sys
    script = """
import sys
import epidemai.nlu.modelo_nlu
import epidemai.nlu.inferencia_nlu
import epidemai.nlu.servico
assert not any(n.startswith(('epidemai.rag', 'epidemai.sql', 'experiments',
    'epidemai.pipeline', 'epidemai.retrieval', 'epidemai.api', 'epidemai.analitico',
    'epidemai.composicao_nlu', 'epidemai.roteador', 'epidemai.claims_guard'))
               for n in sys.modules)
"""
    resultado = subprocess.run([sys.executable, "-c", script], env=os.environ.copy(),
                               capture_output=True, text=True)
    assert resultado.returncode == 0, resultado.stderr


@pytest.mark.parametrize("embedded", [
    None,
    {},
    {"versao_contrato": "1.0.0"},
    {"versao_contrato": "2.0.0", "classes_decisao": list(reversed(decisoes_para_versao("2.0.0")))},
    {"versao_contrato": "2.0.0", "classes_decisao": list(decisoes_para_versao("2.0.0")), "revisao": "b" * 40},
])
def test_servico_rejeita_metadata_checkpoint_antes_encoder(tmp_path, embedded):
    import hashlib

    from epidemai.nlu.servico import ServicoNLU
    checkpoint = tmp_path / "modelo.pt"
    pesos = {"modelo": ModeloNLU(EncoderFalso(), 8, versao_contrato="2.0.0").state_dict()}
    if embedded is not None:
        pesos["config"] = embedded
    torch.save(pesos, checkpoint)
    config = dict(versao_contrato="2.0.0",
                  classes_decisao=list(decisoes_para_versao("2.0.0")),
                  revisao="a" * 40, limite=16, orcamento_tokens=100)
    with pytest.raises(ValueError, match="checkpoint"):
        ServicoNLU(checkpoint=checkpoint, base="nao-carregar", revisao="a" * 40,
                   config=config, sha256_checkpoint=hashlib.sha256(checkpoint.read_bytes()).hexdigest())


def test_metadata_checkpoint_legacy_e_parametros_nao_semanticos():
    from epidemai.nlu.servico import validar_metadata_checkpoint
    legacy = {"modelo": ModeloNLU(EncoderFalso(), 8).state_dict()}
    assert validar_metadata_checkpoint(legacy, {}, "a" * 40) == "1.0.0"
    config = dict(versao_contrato="2.0.0",
                  classes_decisao=list(decisoes_para_versao("2.0.0")),
                  limiar=.8, epoch=10)
    pesos = {"modelo": ModeloNLU(EncoderFalso(), 8, versao_contrato="2.0.0").state_dict(),
             "config": config | dict(limiar=.5, epoch=3)}
    assert validar_metadata_checkpoint(pesos, config, "a" * 40) == "2.0.0"
