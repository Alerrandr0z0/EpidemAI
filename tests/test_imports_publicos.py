"""Contratos de importação pública em processos sem módulos pré-carregados."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def executar(codigo):
    raiz = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        (str(raiz / "src"), str(raiz / "experiments"))))
    resultado = subprocess.run(
        [sys.executable, "-c", codigo], env=env, capture_output=True,
        text=True, timeout=60,
    )
    assert resultado.returncode == 0, resultado.stdout + resultado.stderr


@pytest.mark.parametrize("modulo", ["epidemai", "epidemai.nlu"])
def test_importacao_leve_sem_rede(modulo):
    executar(f"""
import socket
import sys
def bloquear(*args, **kwargs):
    raise AssertionError("importação tentou acessar a rede")
socket.socket.connect = bloquear
socket.create_connection = bloquear
__import__({modulo!r})
for nome in ("pipeline", "retrieval", "context", "config", "llm_client"):
    assert "epidemai." + nome not in sys.modules, nome
for nome in ("torch", "transformers", "sentence_transformers", "huggingface_hub"):
    assert nome not in sys.modules, nome
""")


def test_exports_identidade_e_pickle():
    executar("""
import importlib
import pickle
import socket
import epidemai
def bloquear(*args, **kwargs):
    raise AssertionError("export tentou acessar a rede")
socket.socket.connect = bloquear
socket.create_connection = bloquear
esperados = {
    "config": ("Settings", "settings"),
    "context": ("ContextBlock", "build_context"),
    "guard": ("CitationGuard", "GuardVerdict"),
    "llm_client": ("LlmClient", "LlmIndisponivel"),
    "retrieval": ("Retriever", "SearchHit"),
    "pipeline": ("RagPipeline",),
}
assert set(epidemai.__all__) == {
    nome for nomes in esperados.values() for nome in nomes
}
assert set(epidemai.__all__) <= set(dir(epidemai))
for modulo, nomes in esperados.items():
    for nome in nomes:
        objeto = getattr(epidemai, nome)
        assert objeto is getattr(importlib.import_module("epidemai." + modulo), nome)
        assert getattr(epidemai, nome) is objeto
        if isinstance(objeto, type):
            assert pickle.loads(pickle.dumps(objeto)) is objeto
from epidemai import pipeline
assert pipeline is importlib.import_module("epidemai.pipeline")
try:
    epidemai.export_inexistente
except AttributeError as erro:
    assert "epidemai" in str(erro) and "export_inexistente" in str(erro)
else:
    raise AssertionError("export desconhecido foi aceito")
""")


@pytest.mark.parametrize("primeiro", [
    "from epidemai.pipeline import pipeline",
    "import epidemai.pipeline",
    "import epidemai.api",
])
def test_factory_pipeline_importacoes(primeiro):
    executar(primeiro + """
import importlib
import types
import epidemai
from epidemai.pipeline import pipeline
modulo = importlib.import_module("epidemai.pipeline")
assert callable(pipeline)
assert pipeline is modulo.pipeline
assert isinstance(epidemai.pipeline, types.ModuleType)
assert epidemai.pipeline is modulo
from epidemai import RagPipeline
assert RagPipeline is modulo.RagPipeline
assert epidemai.pipeline is modulo
from epidemai import pipeline as novamente
assert novamente is modulo
""")


def test_settings_nao_carrega_rag():
    executar("""
import sys
from epidemai import Settings, settings
from epidemai.config import Settings as original, settings as instancia
assert Settings is original and settings is instancia
for nome in ("pipeline", "retrieval", "context", "llm_client"):
    assert "epidemai." + nome not in sys.modules, nome
""")
