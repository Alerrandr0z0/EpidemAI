"""Exceções auditadas são válidas somente para bytes explicitamente revisados."""
import hashlib
import json

import pytest

import test_integridade_suite as gate


PATH = "tests/test_pipeline.py"
BASE = "a" * 40
ANTES = b"def test_antigo():\n    assert True\n"
DEPOIS = b"def test_generico():\n    assert 1 == 1\n"
DIFF = f"--- a/{PATH}\n+++ b/{PATH}\n-def test_antigo():\n-    assert True\n"


@pytest.fixture
def revisao(tmp_path, monkeypatch):
    arquivo = tmp_path / PATH
    arquivo.parent.mkdir()
    arquivo.write_bytes(DEPOIS)
    manifesto = {
        "baseline_commit": BASE,
        "reason": "Desacoplamento revisado",
        "user_authorization": "Usuário autorizou ajuste auditado do gate",
        "entries": [{
            "path": PATH,
            "original_sha256": hashlib.sha256(ANTES).hexdigest(),
            "approved_sha256": hashlib.sha256(DEPOIS).hexdigest(),
            "reviewed_tradeoffs": "Âncora SRAG substituída por continuidade genérica",
        }],
    }
    destino = tmp_path / gate.MANIFESTO_MIGRACOES
    destino.parent.mkdir(parents=True)

    def salvar():
        destino.write_text(json.dumps(manifesto))

    def git(args, **kwargs):
        if args[1] == "rev-parse":
            return BASE + "\n"
        if args[1] == "show":
            return ANTES
        raise AssertionError(args)

    monkeypatch.setattr(gate.subprocess, "check_output", git)
    salvar()
    return tmp_path, manifesto, salvar


def test_aprovacao_exata_exclui_so_arquivo_revisado(revisao):
    raiz, _, _ = revisao
    linhas = gate._linhas_sem_migracoes(DIFF, raiz, "main")
    assert "-    assert True" not in linhas


def test_remocao_nao_relacionada_continua_protegida(revisao):
    raiz, _, _ = revisao
    diff = DIFF + "--- a/tests/test_outro.py\n+++ b/tests/test_outro.py\n-    assert False\n"
    linhas = gate._linhas_sem_migracoes(diff, raiz, "main")
    assert "-    assert False" in linhas


@pytest.mark.parametrize("caminho", ["tests/test_outro.py", "tests/test_integridade_suite.py"])
def test_gate_rejeita_remocao_fora_da_aprovacao(revisao, monkeypatch, caminho):
    raiz, _, _ = revisao
    (raiz / ".git").mkdir()
    monkeypatch.setattr(gate, "RAIZ", raiz)
    git_original = gate.subprocess.check_output
    diff = DIFF + f"--- a/{caminho}\n+++ b/{caminho}\n-    assert False\n"

    def git(args, **kwargs):
        return diff if args[1] == "diff" else git_original(args, **kwargs)

    monkeypatch.setattr(gate.subprocess, "check_output", git)
    with pytest.raises(AssertionError, match="assert False"):
        gate.test_sem_remocao_de_testes_ou_asserts()


def test_edicao_futura_de_um_byte_recusa_aprovacao(revisao):
    raiz, _, _ = revisao
    (raiz / PATH).write_bytes(DEPOIS + b"\n")
    with pytest.raises(ValueError, match="approved_sha256"):
        gate._linhas_sem_migracoes(DIFF, raiz, "main")


@pytest.mark.parametrize("modo", ["ausente", "json", "duplicado", "traversal", "gate", "baseline", "blob", "sem_remocao", "autorizacao"])
def test_manifesto_invalido_falha_fechado(revisao, modo):
    raiz, manifesto, salvar = revisao
    diff = DIFF
    if modo == "ausente":
        (raiz / gate.MANIFESTO_MIGRACOES).unlink()
    elif modo == "json":
        (raiz / gate.MANIFESTO_MIGRACOES).write_text("{")
    else:
        if modo == "duplicado":
            manifesto["entries"] *= 2
        elif modo == "traversal":
            manifesto["entries"][0]["path"] = "tests/../tests/test_pipeline.py"
        elif modo == "gate":
            manifesto["entries"][0]["path"] = "tests/test_integridade_suite.py"
        elif modo == "baseline":
            manifesto["baseline_commit"] = "b" * 40
        elif modo == "blob":
            manifesto["entries"][0]["original_sha256"] = "0" * 64
        elif modo == "sem_remocao":
            diff = ""
        elif modo == "autorizacao":
            manifesto["user_authorization"] = ""
        salvar()
    with pytest.raises(ValueError):
        gate._linhas_sem_migracoes(diff, raiz, "main")
