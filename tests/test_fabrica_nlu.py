import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def fabrica(monkeypatch, tmp_path):
    modulo = importlib.import_module("epidemai.nlu.fabrica")
    monkeypatch.setattr(modulo, "_servicos", {})
    monkeypatch.setattr(modulo, "settings", SimpleNamespace(
        nlu_config=None, nlu_checkpoint=tmp_path / "checkpoint.pt",
        nlu_base="base-local", nlu_revisao="revisao-local",
        nlu_sha256="hash-local", nlu_timeout=12,
    ))
    servico = ModuleType("epidemai.nlu.servico")

    class ServicoFake:
        def __init__(self, **kwargs):
            self.parametros = kwargs

    servico.ServicoNLU = ServicoFake
    monkeypatch.setitem(sys.modules, "epidemai.nlu.servico", servico)
    return modulo


def test_importacao_independente_e_lazy():
    codigo = """
import sys
import epidemai.nlu.fabrica
proibidos = {
    'roteador', 'parametrizacao', 'resolvedor', 'executor_generico',
    'pipeline', 'vocabulario', 'servico', 'torch',
}
assert not [
    nome for nome in sys.modules
    if any(parte in proibidos for parte in nome.split('.'))
]
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    resultado = subprocess.run(
        [sys.executable, "-c", codigo], env=env, capture_output=True, text=True,
    )
    assert resultado.returncode == 0, resultado.stderr


def test_defaults_e_singleton_por_configuracao(fabrica):
    primeiro = fabrica.obter_servico_nlu()
    assert fabrica.obter_servico_nlu() is primeiro
    assert primeiro.parametros == {
        "checkpoint": fabrica.settings.nlu_checkpoint,
        "base": "base-local", "revisao": "revisao-local",
        "config": {
            "limite": 384, "orcamento_tokens": 4096, "cabecas_v5": True,
            "cabecas_v6": True, "usar_crf": True, "decodificacao_dag": True,
            "absorver_spans_ponte": True, "fallback_por_componente": True,
        },
        "sha256_checkpoint": "hash-local", "timeout": 12,
    }
    assert primeiro.parametros["config"] is not fabrica.CONFIG_V6
    fabrica.settings.nlu_base = "outra-base"
    assert fabrica.obter_servico_nlu() is not primeiro


def test_configuracao_local_e_chave_canonica(fabrica, tmp_path):
    caminho = tmp_path / "config.json"
    fabrica.settings.nlu_config = caminho
    caminho.write_text(json.dumps({"limite": 32, "usar_crf": False}))
    primeiro = fabrica.obter_servico_nlu()
    assert primeiro.parametros["config"] == {"limite": 32, "usar_crf": False}
    caminho.write_text(json.dumps({"usar_crf": False, "limite": 32}))
    assert fabrica.obter_servico_nlu() is primeiro
    caminho.write_text(json.dumps({"limite": 64, "usar_crf": False}))
    assert fabrica.obter_servico_nlu() is not primeiro


def test_fabrica_repassa_openvino_xml_quando_configurado(fabrica, tmp_path):
    xml = tmp_path / "norberto_encoder_int8.xml"
    fabrica.settings.nlu_openvino_xml = xml
    srv = fabrica.obter_servico_nlu()
    assert srv.parametros["openvino_xml"] == xml
