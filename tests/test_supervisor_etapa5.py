import hashlib
import json
from pathlib import Path

import pytest

from experiments.nlu_caminho_b.supervisor_etapa5 import _executar_processo, supervisionar


def _resultado(raiz: Path, braco: str):
    destino = raiz / f"cb_{braco}_s42"
    destino.mkdir()
    modelo = b"checkpoint"
    (destino / "melhor_fp16.pt").write_bytes(modelo)
    (destino / "status.json").write_text('{"etapa":"concluido"}')
    (destino / "resumo_etapa5_norberto_s42.json").write_text(json.dumps({
        "braco": braco, "seed": 42,
        "sha256_fp16": hashlib.sha256(modelo).hexdigest(),
        "dev_transferencia_b": {"n": 150},
    }))


def test_supervisor_executa_em_ordem_e_persiste_resultado(tmp_path):
    chamadas = []

    def executar(braco):
        chamadas.append(braco)
        _resultado(tmp_path, braco)
        return 0

    supervisionar(tmp_path, 42, executar)
    assert chamadas == ["controle", "candidata"]
    status = json.loads((tmp_path / "supervisor_s42.json").read_text())
    assert status["estado"] == "concluido"
    assert set(status["resultados"]) == {"controle", "candidata"}
    with pytest.raises(FileExistsError):
        supervisionar(tmp_path, 42, executar)
    assert chamadas == ["controle", "candidata"]


@pytest.mark.parametrize("modo", ["falha", "sem_resultado", "hash_divergente"])
def test_supervisor_bloqueia_candidata_se_controle_nao_confiavel(tmp_path, modo):
    chamadas = []

    def executar(braco):
        chamadas.append(braco)
        if modo == "falha":
            return 1
        if modo == "hash_divergente":
            _resultado(tmp_path, braco)
            (tmp_path / "cb_controle_s42" / "melhor_fp16.pt").write_bytes(b"alterado")
        return 0

    with pytest.raises(RuntimeError):
        supervisionar(tmp_path, 42, executar)
    assert chamadas == ["controle"]
    assert json.loads((tmp_path / "supervisor_s42.json").read_text())["estado"] == "falhou"


def test_retomada_preserva_controle_concluido_sem_reexecuta_lo(tmp_path):
    chamadas = []

    def primeira(braco):
        chamadas.append(braco)
        if braco == "controle":
            _resultado(tmp_path, braco)
            return 0
        return 1

    with pytest.raises(RuntimeError):
        supervisionar(tmp_path, 42, primeira)

    def segunda(braco):
        chamadas.append(braco)
        _resultado(tmp_path, braco)
        return 0

    supervisionar(tmp_path, 42, segunda, retomar=True)
    assert chamadas == ["controle", "candidata", "candidata"]
    assert json.loads((tmp_path / "supervisor_s42.json").read_text())["estado"] == "concluido"


def test_retomada_recusa_estado_incerto_e_artefato_alterado(tmp_path):
    status = tmp_path / "supervisor_s42.json"
    status.write_text(json.dumps({"estado": "executando", "seed": 42, "resultados": {}}))
    with pytest.raises(RuntimeError, match="incerto"):
        supervisionar(tmp_path, 42, lambda _: pytest.fail("não deve executar"), retomar=True)
    _resultado(tmp_path, "controle")
    status.write_text(json.dumps({
        "estado": "falhou", "seed": 42,
        "resultados": {"controle": {"sha256_resumo": "0" * 64, "sha256_fp16": "0" * 64}},
    }))
    with pytest.raises(RuntimeError, match="diverge"):
        supervisionar(tmp_path, 42, lambda _: pytest.fail("não deve executar"), retomar=True)


def test_trava_existente_bloqueia_supervisor_concorrente(tmp_path):
    (tmp_path / "supervisor_s42.lock").write_text("ativo")
    with pytest.raises(FileExistsError):
        supervisionar(tmp_path, 42, lambda _: pytest.fail("não deve executar"))
    assert (tmp_path / "supervisor_s42.lock").read_text() == "ativo"


def test_retomada_de_controle_parcial_exige_checkpoint_e_saida_confirmada(tmp_path):
    import torch

    chamadas = []
    pasta = tmp_path / "cb_controle_s42"

    def primeira(braco):
        chamadas.append((braco, False))
        pasta.mkdir()
        for nome in ("ultimo.pt", "melhor.pt"):
            torch.save({"epoca": 1}, pasta / nome)
        (pasta / "status.json").write_text('{"epoca":1}')
        (pasta / "config_treino.json").write_text("{}")
        return 1

    with pytest.raises(RuntimeError):
        supervisionar(tmp_path, 42, primeira)

    def retomar(braco):
        chamadas.append((braco, True))
        return 1

    with pytest.raises(RuntimeError, match="execução falhou"):
        supervisionar(tmp_path, 42, lambda _: 0, retomar=True, executar_retomada=retomar)
    assert chamadas == [("controle", False), ("controle", True)]


def test_retomada_parcial_recusa_saida_incertа(tmp_path):
    status = tmp_path / "supervisor_s42.json"
    status.write_text(json.dumps({"estado": "falhou", "seed": 42, "resultados": {},
                                  "braco": "controle"}))
    with pytest.raises(RuntimeError, match="incerto"):
        supervisionar(tmp_path, 42, lambda _: pytest.fail("não deve executar"),
                      retomar=True, executar_retomada=lambda _: pytest.fail("não deve retomar"))


def test_execucao_bloqueia_quando_descendente_permanece_ativo(tmp_path):
    import os
    import signal
    import sys

    pidfile = tmp_path / "pid"
    filho = f"import os,time; open({str(pidfile)!r},'w').write(str(os.getpid())); time.sleep(30)"
    pai = (
        "import subprocess,sys,time,os; "
        f"subprocess.Popen([sys.executable,'-c',{filho!r}]); "
        f"p={str(pidfile)!r}; "
        "exec('while not os.path.exists(p):\\n time.sleep(.01)'); sys.exit(1)"
    )
    try:
        with pytest.raises(RuntimeError, match="descendentes"):
            _executar_processo([sys.executable, "-c", pai])
    finally:
        if pidfile.exists():
            os.kill(int(pidfile.read_text()), signal.SIGTERM)


def test_execucao_recolhe_processo_sem_descendentes():
    import sys

    assert _executar_processo([sys.executable, "-c", "raise SystemExit(3)"]) == 3


def test_retomada_sem_pasta_recusa_excecao_de_estado_incerto(tmp_path):
    def primeira(braco):
        if braco == "controle":
            _resultado(tmp_path, braco)
            return 0
        raise OSError("conexão perdida")

    with pytest.raises(OSError):
        supervisionar(tmp_path, 42, primeira)
    with pytest.raises(RuntimeError, match="incerto"):
        supervisionar(tmp_path, 42, lambda _: pytest.fail("não deve executar"), retomar=True)


@pytest.mark.parametrize("retorno", [-9, True])
def test_retomada_sem_pasta_recusa_retorno_nao_confirmado(tmp_path, retorno):
    _resultado(tmp_path, "controle")
    import experiments.nlu_caminho_b.supervisor_etapa5 as supervisor

    registro = {
        "estado": "falhou", "seed": 42, "braco": "candidata", "retorno": retorno,
        "resultados": {"controle": supervisor._verificar(tmp_path, "controle", 42)},
    }
    (tmp_path / "supervisor_s42.json").write_text(json.dumps(registro))
    with pytest.raises(RuntimeError, match="incerto"):
        supervisionar(tmp_path, 42, lambda _: pytest.fail("não deve executar"), retomar=True)


def test_main_liga_executar_processo_retomar_e_modelo(tmp_path, monkeypatch):
    import experiments.nlu_caminho_b.supervisor_etapa5 as supervisor

    chamadas = []
    monkeypatch.setenv("EPIDEMAI_ETAPA5_DRIVE", str(tmp_path))
    monkeypatch.setattr(supervisor.os.path, "ismount", lambda p: str(p) == "/content/drive")

    def fake_supervisionar(raiz, seed, executar, *, retomar=False, executar_retomada=None, modelo="norberto"):
        chamadas.append((raiz, seed, retomar, modelo, executar("controle"), executar_retomada("candidata")))

    monkeypatch.setattr(supervisor, "supervisionar", fake_supervisionar)
    monkeypatch.setattr(supervisor, "_executar_processo", lambda cmd: (chamadas.append(cmd), 0)[1])

    supervisor.main(["--modelo", "debertinha", "--seed", "42", "--retomar"])
    assert any("--retomar" in c and "--modelo" in c and "debertinha" in c for c in chamadas if isinstance(c, list))
    assert any(isinstance(c, tuple) and c[2] is True and c[3] == "debertinha" for c in chamadas)
