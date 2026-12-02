import hashlib
import json
from pathlib import Path

import pytest

from experiments.nlu_caminho_b.supervisor_etapa5 import supervisionar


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
