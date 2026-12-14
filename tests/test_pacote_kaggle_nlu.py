"""Empacotamento local com fixtures: não acessa Kaggle nem pesos reais."""

import hashlib
import json
import os
import subprocess
import sys

import pytest

from experiments.dataset_analitico.pacote_kaggle_nlu import preparar_pacote_nlu
from experiments.dataset_analitico.ponte_kaggle_nlu import preparar_execucao_offline
from test_treinar_nlu_cli import preparar


def preparar_pacote_fixture(tmp_path):
    args = preparar(tmp_path)
    modelo = tmp_path / "modelo"
    modelo.mkdir()
    for nome in ("config.json", "tokenizer.json", "model.safetensors"):
        (modelo / nome).write_bytes(b"fixture nao sao pesos")
    (modelo / "credenciais.env").write_text("SEGREDO", encoding="utf-8")
    (args.base / "confirmatorio.jsonl").write_text("RESERVADO", encoding="utf-8")
    destino = tmp_path / "pacote"
    kwargs = dict(manifesto_treino=args.manifesto_treino, sha256_manifesto_treino=args.sha256_manifesto_treino,
                  manifesto_dev=args.manifesto_dev, sha256_manifesto_dev=args.sha256_manifesto_dev,
                  config=args.config, modelo=modelo, destino=destino)
    return args, kwargs


def test_pacote_exclui_reserva_e_credenciais(tmp_path):
    args, kwargs = preparar_pacote_fixture(tmp_path)
    resultado = preparar_pacote_nlu(args.base, **kwargs)
    destino = kwargs["destino"]
    arquivos = [p for p in destino.rglob("*") if p.is_file()]
    assert all(b"RESERVADO" not in p.read_bytes() and b"SEGREDO" not in p.read_bytes() for p in arquivos)
    assert resultado["manifesto_treino_sha256"] == args.sha256_manifesto_treino
    assert (destino / "modelo" / "model.safetensors").read_bytes() == b"fixture nao sao pesos"


def test_runtime_snapshot_standalone(tmp_path):
    args, kwargs = preparar_pacote_fixture(tmp_path)
    preparar_pacote_nlu(args.base, **kwargs)
    codigo = kwargs["destino"] / "codigo"
    ambiente = {**os.environ, "PYTHONPATH": str(codigo)}
    processo = subprocess.run(
        [sys.executable, "-c",
         "import sys; from epidemai.nlu import modelo_nlu, inferencia_nlu; "
         "from experiments.dataset_analitico import treinar_nlu_cli; "
         "assert 'epidemai.pipeline' not in sys.modules; "
         "assert all('/src/epidemai' not in str(getattr(m, '__file__', '')) "
         "for n,m in sys.modules.items() if n.startswith('epidemai'))"],
        cwd=tmp_path, env=ambiente, capture_output=True, text=True,
    )
    assert processo.returncode == 0, processo.stderr


def test_hash_divergente_aborta_antes_do_treino(tmp_path):
    args, kwargs = preparar_pacote_fixture(tmp_path)
    kwargs["sha256_manifesto_treino"] = "0" * 64
    with pytest.raises(ValueError, match="hash"):
        preparar_pacote_nlu(args.base, **kwargs)
    assert not kwargs["destino"].exists()


def test_notebook_chama_cli_conjunta(tmp_path):
    args, kwargs = preparar_pacote_fixture(tmp_path)
    resultado = preparar_pacote_nlu(args.base, **kwargs)
    pacote = kwargs["destino"]
    for nome in ("manifesto_treino", "manifesto_dev"):
        assert hashlib.sha256((pacote / resultado[nome]).read_bytes()).hexdigest() == resultado[nome + "_sha256"]
    notebook = json.loads((pacote / "kaggle_unificado.ipynb").read_text())
    codigo = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    ambiente = {**os.environ, "NLU_PACOTE": str(pacote),
                "NLU_INVENTARIO_SHA256": hashlib.sha256((pacote / "inventario.json").read_bytes()).hexdigest()}
    processo = subprocess.run([sys.executable, "-c", codigo], cwd=tmp_path, env=ambiente,
                              capture_output=True, text=True, check=False)
    assert processo.returncode == 0, processo.stderr
    assert '"preflight": true' in processo.stdout


def test_manifesto_nao_pode_disfarcar_reserva_como_treino(tmp_path, monkeypatch):
    from pathlib import Path

    args, kwargs = preparar_pacote_fixture(tmp_path)
    manifesto = json.loads(args.manifesto_treino.read_text())
    manifesto["arquivos"][0]["caminho"] = "confirmatorio.jsonl"
    args.manifesto_treino.write_text(json.dumps(manifesto), encoding="utf-8")
    kwargs["sha256_manifesto_treino"] = hashlib.sha256(args.manifesto_treino.read_bytes()).hexdigest()
    original = Path.read_bytes

    def guardado(path):
        assert path.name != "confirmatorio.jsonl"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guardado)
    with pytest.raises(ValueError, match="reservado"):
        preparar_pacote_nlu(args.base, **kwargs)


def test_notebook_aborta_se_pacote_for_adulterado(tmp_path):
    args, kwargs = preparar_pacote_fixture(tmp_path)
    preparar_pacote_nlu(args.base, **kwargs)
    pacote = kwargs["destino"]
    (pacote / "dados" / "treino.jsonl").write_text("adulterado")
    notebook = json.loads((pacote / "kaggle_unificado.ipynb").read_text())
    codigo = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    processo = subprocess.run([sys.executable, "-c", codigo], cwd=tmp_path,
                              env={**os.environ, "NLU_PACOTE": str(pacote),
                                   "NLU_INVENTARIO_SHA256": hashlib.sha256((pacote / "inventario.json").read_bytes()).hexdigest()},
                              capture_output=True, text=True, check=False)
    assert processo.returncode != 0
    assert "divergente" in processo.stderr


def test_ponte_offline_fixa_modelo_local_e_nao_executa_treino(tmp_path):
    args, kwargs = preparar_pacote_fixture(tmp_path)
    preparar_pacote_nlu(args.base, **kwargs)
    pacote = kwargs["destino"]
    sha = hashlib.sha256((pacote / "inventario.json").read_bytes()).hexdigest()
    ponte = preparar_execucao_offline(pacote, tmp_path / "execucao", sha256_inventario=sha)
    config = json.loads((tmp_path / "execucao" / "config_offline.json").read_text())
    assert config["modelo"] == str((tmp_path / "execucao" / "snapshot" / "modelo").resolve())
    assert config["revisao"] == json.loads((pacote / "config_treino.json").read_text())["revisao"]
    assert ponte["sha256_config_original"] == hashlib.sha256((pacote / "config_treino.json").read_bytes()).hexdigest()
    assert ponte["ambiente"]["HF_HUB_OFFLINE"] == "1"
    assert "--preflight" in ponte["comando_preflight"]
    assert ponte["comando_treino"] is None
    assert not (tmp_path / "execucao" / "saida").exists()


def test_ponte_nao_prepara_treino_com_somente_uma_autorizacao(tmp_path):
    args, kwargs = preparar_pacote_fixture(tmp_path)
    preparar_pacote_nlu(args.base, **kwargs)
    pacote = kwargs["destino"]
    sha = hashlib.sha256((pacote / "inventario.json").read_bytes()).hexdigest()
    apenas_treino = preparar_execucao_offline(pacote, tmp_path / "a", sha256_inventario=sha,
                                             autorizacao_treino="SIM")
    apenas_gpu = preparar_execucao_offline(pacote, tmp_path / "b", sha256_inventario=sha,
                                          autoriza_gpu=True)
    assert apenas_treino["comando_treino"] is None
    assert apenas_gpu["comando_treino"] is None


def test_ponte_usa_snapshots_quando_montagem_original_muda(tmp_path):
    args, kwargs = preparar_pacote_fixture(tmp_path)
    preparar_pacote_nlu(args.base, **kwargs)
    pacote = kwargs["destino"]
    sha = hashlib.sha256((pacote / "inventario.json").read_bytes()).hexdigest()
    trabalho = tmp_path / "execucao"
    ponte = preparar_execucao_offline(pacote, trabalho, sha256_inventario=sha)
    (pacote / "modelo" / "model.safetensors").write_bytes(b"mudou")
    (pacote / "dados" / "treino.jsonl").write_bytes(b"mudou")
    (pacote / "codigo" / "experiments" / "dataset_analitico" / "treinar_nlu_cli.py").write_text(
        "raise RuntimeError('código original adulterado')\n", encoding="utf-8"
    )
    assert (trabalho / "snapshot" / "modelo" / "model.safetensors").read_bytes() == b"fixture nao sao pesos"
    ambiente = {**os.environ, **ponte["ambiente"]}
    processo = subprocess.run(ponte["comando_preflight"], cwd=tmp_path, env=ambiente,
                              capture_output=True, text=True, check=False)
    assert processo.returncode == 0, processo.stderr
    assert '"preflight": true' in processo.stdout


def test_ponte_recusa_inventario_ou_peso_alterado(tmp_path):
    args, kwargs = preparar_pacote_fixture(tmp_path)
    preparar_pacote_nlu(args.base, **kwargs)
    pacote = kwargs["destino"]
    sha = hashlib.sha256((pacote / "inventario.json").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="inventário"):
        preparar_execucao_offline(pacote, tmp_path / "x", sha256_inventario="0" * 64)
    (pacote / "modelo" / "model.safetensors").write_bytes(b"alterado")
    with pytest.raises(ValueError, match="divergente"):
        preparar_execucao_offline(pacote, tmp_path / "y", sha256_inventario=sha)
    assert not (tmp_path / "y").exists()


def test_comando_treino_so_e_preparado_com_autorizacao_explicita(tmp_path):
    args, kwargs = preparar_pacote_fixture(tmp_path)
    preparar_pacote_nlu(args.base, **kwargs)
    pacote = kwargs["destino"]
    sha = hashlib.sha256((pacote / "inventario.json").read_bytes()).hexdigest()
    ponte = preparar_execucao_offline(pacote, tmp_path / "execucao", sha256_inventario=sha,
                                      autorizacao_treino="SIM", autoriza_gpu=True)
    assert "--autorizacao-treino" in ponte["comando_treino"]
    assert "--autoriza-gpu" in ponte["comando_treino"]
    assert "--preflight" not in ponte["comando_treino"]
    assert not (tmp_path / "execucao" / "saida").exists()


def test_gerar_pacote_kaggle_aceita_chaves_opcionais_config_treino(tmp_path):
    args, kwargs = preparar_pacote_fixture(tmp_path)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config.update({
        "taxa_cabecas": 3e-4,
        "weight_decay": 0.01,
        "jitter_spans": 0.1,
        "pesos_perda": {"bio": 1.0, "decisao": 1.5, "dependencia": 1.0},
    })
    args.config.write_text(json.dumps(config), encoding="utf-8")
    resultado = preparar_pacote_nlu(args.base, **kwargs)
    pacote_cfg = json.loads((kwargs["destino"] / "config_treino.json").read_text(encoding="utf-8"))
    assert pacote_cfg["taxa_cabecas"] == 3e-4
    assert pacote_cfg["pesos_perda"]["decisao"] == 1.5
    assert "config_treino.json" in resultado["arquivos"]

    config["campo_desconhecido"] = 123
    args.config.write_text(json.dumps(config), encoding="utf-8")
    kwargs["destino"] = tmp_path / "pacote_invalido"
    with pytest.raises(ValueError, match="não permitidos"):
        preparar_pacote_nlu(args.base, **kwargs)


def test_gerar_pacote_kaggle_aceita_novas_opcoes_v2_e_valida(tmp_path):
    args, kwargs = preparar_pacote_fixture(tmp_path)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    from epidemai.nlu.contrato_nlu_unificado import decisoes_para_versao
    config.update({
        "classes_decisao": list(decisoes_para_versao("2.0.0")),
        "pesos_classes_bio": [1.5, 4.0, 1.0],
        "pesos_classes_decisao": [1.0, 1.5, 2.0, 2.0, 1.0],
        "label_smoothing_decisao": 0.05,
        "pos_weight_dependencia": 3.0,
        "clip_grad_norm": 1.0,
        "warmup_proporcao": 0.1,
        "decaimento_cosseno": True,
    })
    args.config.write_text(json.dumps(config), encoding="utf-8")
    preparar_pacote_nlu(args.base, **kwargs)
    pacote_cfg = json.loads((kwargs["destino"] / "config_treino.json").read_text(encoding="utf-8"))
    assert pacote_cfg["pos_weight_dependencia"] == 3.0
    assert pacote_cfg["decaimento_cosseno"] is True

    config["warmup_proporcao"] = 0.8
    args.config.write_text(json.dumps(config), encoding="utf-8")
    kwargs["destino"] = tmp_path / "pacote_warmup_invalido"
    with pytest.raises(ValueError, match="warmup_proporcao"):
        preparar_pacote_nlu(args.base, **kwargs)


def test_ponte_offline_configura_ambiente_anti_deadlock(tmp_path):
    args, kwargs = preparar_pacote_fixture(tmp_path)
    preparar_pacote_nlu(args.base, **kwargs)
    pacote = kwargs["destino"]
    sha = hashlib.sha256((pacote / "inventario.json").read_bytes()).hexdigest()

    ponte_cpu = preparar_execucao_offline(pacote, tmp_path / "exec_cpu", sha256_inventario=sha)
    assert ponte_cpu["ambiente"]["PYTHONUNBUFFERED"] == "1"
    assert ponte_cpu["ambiente"]["TOKENIZERS_PARALLELISM"] == "false"
    assert ponte_cpu["ambiente"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert ponte_cpu["ambiente"]["OMP_NUM_THREADS"] == "2"
    assert ponte_cpu["ambiente"]["MKL_NUM_THREADS"] == "2"
    assert ponte_cpu["ambiente"]["OPENBLAS_NUM_THREADS"] == "2"
    assert ponte_cpu["ambiente"]["PYDEVD_DISABLE_FILE_VALIDATION"] == "1"
    assert "CUDA_VISIBLE_DEVICES" not in ponte_cpu["ambiente"]
    assert "-u" in ponte_cpu["comando_preflight"]

    ponte_gpu = preparar_execucao_offline(
        pacote, tmp_path / "exec_gpu", sha256_inventario=sha,
        autorizacao_treino="SIM", autoriza_gpu=True,
    )
    assert ponte_gpu["ambiente"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert "-u" in ponte_gpu["comando_treino"]


def test_pacote_e_ponte_k5_com_dev_calibracao_e_opcoes(tmp_path):
    from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho, decisoes_para_versao

    args, kwargs = preparar_pacote_fixture(tmp_path)
    base = args.base

    def gravar_jsonl(nome: str, id_: str, familia: str) -> str:
        registro = AnotacaoNLU(
            versao="2.0.0", id=id_, familia_id=familia,
            entrada=EntradaNLU(pergunta="Óbito em SP", historico=[]),
            componentes=[ComponenteNLU(
                id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=5, texto="Óbito"),
                decisao="executar", depende_de=[],
            )],
            esclarecimento=None,
        )
        caminho = base / nome
        caminho.write_text(registro.model_dump_json() + "\n", encoding="utf-8")
        return hashlib.sha256(caminho.read_bytes()).hexdigest()

    arquivos_meta = [
        ("treino.jsonl", "treino", "e1", "fam-1", args.manifesto_treino),
        ("dev.jsonl", "desenvolvimento", "e2", "fam-2", args.manifesto_dev),
        ("dev_calibracao.jsonl", "desenvolvimento", "e3", "fam-3", base / "manifesto_dev_calibracao.json"),
    ]
    hashes_man = {}
    for arq, papel, id_, fam, destino_man in arquivos_meta:
        sha_dados = gravar_jsonl(arq, id_, fam)
        destino_man.write_text(json.dumps({
            "versao": "2.0.0",
            "arquivos": [{
                "papel": papel, "caminho": arq, "sha256": sha_dados,
                "ids": [id_], "familias": [fam],
            }],
        }), encoding="utf-8")
        hashes_man[arq] = hashlib.sha256(destino_man.read_bytes()).hexdigest()

    kwargs["sha256_manifesto_treino"] = hashes_man["treino.jsonl"]
    kwargs["sha256_manifesto_dev"] = hashes_man["dev.jsonl"]
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config.update({
        "versao_contrato": "2.0.0",
        "classes_decisao": list(decisoes_para_versao("2.0.0")),
        "calibracao_seletiva": {"cobertura_minima": 0.6},
        "revisao_tokenizer": "f15ef7e1998ba249d1ec5e52a70a59903f984baa",
    })
    args.config.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="dev_calibracao"):
        preparar_pacote_nlu(base, **kwargs)

    kwargs["destino"] = tmp_path / "pacote_k5"
    kwargs["manifesto_dev_calibracao"] = base / "manifesto_dev_calibracao.json"
    kwargs["sha256_manifesto_dev_calibracao"] = hashes_man["dev_calibracao.jsonl"]
    resultado = preparar_pacote_nlu(base, **kwargs)
    assert resultado["manifesto_dev_calibracao"] == "manifesto_dev_calibracao.json"
    assert resultado["manifesto_dev_calibracao_sha256"] == hashes_man["dev_calibracao.jsonl"]
    assert "manifesto_dev_calibracao.json" in resultado["arquivos"]
    assert "dados/dev_calibracao.jsonl" in resultado["arquivos"]

    pacote = kwargs["destino"]
    sha_inv = hashlib.sha256((pacote / "inventario.json").read_bytes()).hexdigest()
    ponte = preparar_execucao_offline(pacote, tmp_path / "exec_k5", sha256_inventario=sha_inv)
    assert "--manifesto-dev-calibracao" in ponte["comando_preflight"]
    processo = subprocess.run(
        ponte["comando_preflight"], cwd=tmp_path,
        env={**os.environ, **ponte["ambiente"]},
        capture_output=True, text=True, check=False,
    )
    assert processo.returncode == 0, processo.stderr
    assert '"preflight": true' in processo.stdout
    assert '"manifesto_dev_calibracao"' in processo.stdout


def test_pacote_compartilha_schema_com_cli_e_aceita_opcoes_dag_global(tmp_path):
    from experiments.dataset_analitico import pacote_kaggle_nlu, treinar_nlu_cli

    assert pacote_kaggle_nlu._CONFIG is treinar_nlu_cli.CAMPOS_CONFIG_OBRIGATORIOS
    assert pacote_kaggle_nlu._CONFIG_OPCIONAL is treinar_nlu_cli.CAMPOS_CONFIG_OPCIONAIS

    args, kwargs = preparar_pacote_fixture(tmp_path)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config.update({"decodificacao_global_dag": True, "modo_confianca_seletiva": "margem_dag"})
    args.config.write_text(json.dumps(config), encoding="utf-8")
    resultado = preparar_pacote_nlu(args.base, **kwargs)
    pacote_cfg = json.loads((kwargs["destino"] / "config_treino.json").read_text(encoding="utf-8"))
    assert pacote_cfg["decodificacao_global_dag"] is True
    assert pacote_cfg["modo_confianca_seletiva"] == "margem_dag"
    assert "config_treino.json" in resultado["arquivos"]

    config["modo_confianca_seletiva"] = "modo_desconhecido"
    args.config.write_text(json.dumps(config), encoding="utf-8")
    kwargs["destino"] = tmp_path / "pacote_modo_invalido"
    with pytest.raises(ValueError, match="modo_confianca_seletiva"):
        preparar_pacote_nlu(args.base, **kwargs)
