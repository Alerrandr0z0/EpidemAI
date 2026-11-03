from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def _modulo():
    import sys
    pasta = Path(__file__).parents[1] / "experiments"
    if str(pasta) not in sys.path:
        sys.path.insert(0, str(pasta))
    spec = importlib.util.spec_from_file_location("publicar_em_teste", pasta / "publicar_indice.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture
def workflow():
    return _modulo()


def test_snapshot_historico_contem_runtime_da_revisao_sem_alterar_worktree(workflow, tmp_path):
    snapshot = workflow._snapshot_historico(tmp_path)
    assert (snapshot / "epidemai" / "pipeline.py").is_file()
    texto = (snapshot / "epidemai" / "retrieval.py").read_text(encoding="utf-8")
    assert "class RetrievalTrace" in texto
    assert "def warmup_reranker" not in texto


def test_workflow_so_publica_mesmo_hash_apos_gate(workflow, tmp_path, monkeypatch, capsys):
    passos = []
    destino = tmp_path / "ativo.db"
    destino.write_bytes(b"antigo")
    identidade = SimpleNamespace(corpus_hash="a" * 64)

    def build(docs, candidato, cache):
        passos.append("build")
        candidato.write_bytes(b"candidato")

    def validar(candidato):
        passos.append("validate")
        return identidade

    def benchmark(controle, candidato, gabarito, cache):
        passos.append("benchmark")
        return {"complete": True, "gate": {"status": "pass"},
                "candidate_hash": identidade.corpus_hash}

    def publicar(candidato, destino):
        passos.append("publish")
        candidato.replace(destino)

    monkeypatch.setattr(workflow, "_build", build)
    monkeypatch.setattr(workflow, "validar_candidato", validar)
    monkeypatch.setattr(workflow, "_benchmark", benchmark)
    monkeypatch.setattr(workflow, "publicar_candidato", publicar)
    assert workflow.run(tmp_path, destino, tmp_path / "g.json", tmp_path / "cache") == 0
    assert passos == ["build", "validate", "benchmark", "validate", "publish"]
    assert "reinici" in capsys.readouterr().out.lower()


def test_controle_legado_quando_arquivo_destino_nao_existe(workflow, tmp_path):
    destino = tmp_path / "nao_existe.db"
    assert workflow._controle_legado(destino) is False


@pytest.mark.parametrize("motivo", ["gate", "hash", "erro"])
def test_workflow_nao_publica_e_limpa_candidato_em_falha(workflow, tmp_path, monkeypatch, motivo):
    destino = tmp_path / "ativo.db"
    destino.write_bytes(b"antigo")
    criados = []

    def build(docs, candidato, cache):
        criados.append(candidato)
        candidato.write_bytes(b"candidato")

    def benchmark(*_):
        if motivo == "erro":
            raise RuntimeError("worker falhou")
        return {"complete": True, "gate": {"status": "fail" if motivo == "gate" else "pass"},
                "candidate_hash": "b" * 64 if motivo == "hash" else "a" * 64}

    monkeypatch.setattr(workflow, "_build", build)
    monkeypatch.setattr(workflow, "validar_candidato", lambda _: SimpleNamespace(corpus_hash="a" * 64))
    monkeypatch.setattr(workflow, "_benchmark", benchmark)
    monkeypatch.setattr(workflow, "publicar_candidato", lambda *_: pytest.fail("não publicar"))
    with pytest.raises((RuntimeError, ValueError)):
        workflow.run(tmp_path, destino, tmp_path / "g.json", tmp_path / "cache")
    assert destino.read_bytes() == b"antigo"
    assert not criados[0].exists()
