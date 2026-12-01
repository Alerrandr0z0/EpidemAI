import json
import os
import subprocess
from pathlib import Path

CONTROLLER = Path("data/dataset_analitico/nlu_unificado/v7/auditoria/retomada_objetiva/d3/controller.sh")


def rodar_controller(tmp_path, *, falha=False):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    registro = tmp_path / "chamadas.jsonl"
    fake = bin_dir / "colab"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "with open(os.environ['REGISTRO'], 'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
        "if sys.argv[1]=='exec' and os.environ['FALHA']=='1': sys.exit(1)\n"
        "if sys.argv[1]=='download': Path(sys.argv[-1]).write_text('{\"melhor_epoca\":8}')\n"
    )
    fake.chmod(0o755)
    local = tmp_path / "estado"
    local.mkdir()
    home = tmp_path / "home"
    legado = home / ".local/state/epidemai/e41-d3-par1"
    legado.mkdir(parents=True)
    for arm in ("controle", "candidata"):
        (local / f"pacote_v7_d3_{arm}.zip").write_bytes(b"teste")
        (legado / f"pacote_v7_d3_{arm}.zip").write_bytes(b"teste")
    resultado = subprocess.run(
        ["bash", str(CONTROLLER)],
        env={**os.environ, "HOME": str(home), "PATH": f"{bin_dir}:{os.environ['PATH']}",
             "D3_LOCAL_ROOT": str(local), "D3_SESSION": "teste",
             "D3_DRIVE_ROOT": "/content/drive/MyDrive/teste-d3",
             "REGISTRO": str(registro), "FALHA": "1" if falha else "0"},
        capture_output=True, text=True, timeout=10,
    )
    chamadas = [json.loads(l) for l in registro.read_text().splitlines()]
    return resultado, chamadas, local


def test_controller_nao_relanca_apos_desconexao(tmp_path):
    resultado, chamadas, local = rodar_controller(tmp_path, falha=True)
    assert resultado.returncode != 0
    assert len([c for c in chamadas if c[0] == "exec"]) == 1
    assert not (local / "controle/concluido").exists()
    assert not (local / "candidata/concluido").exists()


def test_controller_executa_par_em_sequencia_com_retomada_obrigatoria(tmp_path):
    resultado, chamadas, local = rodar_controller(tmp_path)
    assert resultado.returncode == 0, resultado.stderr
    execs = [c for c in chamadas if c[0] == "exec"]
    assert len(execs) == 2
    assert "D3_VARIANTE=controle" in execs[0]
    assert "D3_EXIGIR_RETOMADA=1" in execs[0]
    assert "D3_VARIANTE=candidata" in execs[1]
    assert "D3_EXIGIR_RETOMADA=0" in execs[1]
    assert "D3_DRIVE_ROOT=/content/drive/MyDrive/teste-d3" in execs[0]
    assert (local / "controle/concluido").exists()
    assert (local / "candidata/concluido").exists()
