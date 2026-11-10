import json
import shutil
from pathlib import Path

import pytest

from experiments.dataset_analitico.kaggle import verificar_exports

BASE = Path("data/dataset_analitico/v0/exports")


def test_preflight_confere_contagens():
    result = verificar_exports(BASE)
    assert result["contagens"]["generativo"] == {"treino":35,"desenvolvimento":13,"teste":12}
    assert result["arquivos_verificados"] == 11


def test_preflight_rejeita_corrupcao(tmp_path):
    shutil.copytree(BASE, tmp_path / "exports")
    (tmp_path / "exports/generativo/treino.jsonl").write_bytes(b"corrompido")
    with pytest.raises(ValueError, match="integridade"):
        verificar_exports(tmp_path / "exports")


def test_preflight_rejeita_path_externo(tmp_path):
    shutil.copytree(BASE, tmp_path / "exports")
    path = tmp_path / "exports/manifesto.json"
    manifest = json.loads(path.read_text())
    manifest["arquivos"]["../fora"] = {"sha256":"a"*64,"bytes":0}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="arquivos"):
        verificar_exports(tmp_path / "exports")
