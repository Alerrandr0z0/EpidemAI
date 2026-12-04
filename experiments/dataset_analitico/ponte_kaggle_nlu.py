"""Ponte local/offline para a CLI; prepara comandos, nunca os executa."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def _sha(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()


def preparar_execucao_offline(pacote: Path, trabalho: Path, *, sha256_inventario: str,
                              autorizacao_treino: str | None = None,
                              autoriza_gpu: bool = False) -> dict:
    """Verifica snapshots e prepara config derivada, sem carregar pesos ou executar CLI.

    O hash do inventário deve vir de registro externo independente. O inventário
    não autentica a origem dos pesos nem substitui autorização de upload.
    """
    pacote, trabalho = Path(pacote).resolve(strict=True), Path(trabalho)
    if trabalho.is_symlink() or (trabalho.exists() and (not trabalho.is_dir() or any(trabalho.iterdir()))):
        raise ValueError("diretório de trabalho deve estar vazio")
    if trabalho.resolve() == pacote or trabalho.resolve().is_relative_to(pacote):
        raise ValueError("trabalho deve ficar fora do pacote")
    arquivo_inventario = pacote / "inventario.json"
    if arquivo_inventario.is_symlink():
        raise ValueError("inventário não pode ser symlink")
    inventario_bytes = arquivo_inventario.read_bytes()
    if _sha(inventario_bytes) != sha256_inventario:
        raise ValueError("hash do inventário divergente")
    inventario = json.loads(inventario_bytes)
    arquivos = inventario.get("arquivos")
    if not isinstance(arquivos, dict):
        raise ValueError("inventário sem arquivos")
    obrigatorios = {"config_treino.json", "modelo/config.json", "modelo/tokenizer.json",
                    "modelo/model.safetensors", "codigo/experiments/dataset_analitico/treinar_nlu_cli.py",
                    "manifesto_treino.json", "manifesto_desenvolvimento.json"}
    if not obrigatorios <= arquivos.keys():
        raise ValueError("pacote sem artefatos offline obrigatórios")
    verificados = {}
    for nome, esperado in arquivos.items():
        if not isinstance(nome, str):
            raise ValueError("caminho de inventário inválido")
        relativo = Path(nome)
        if relativo.is_absolute() or ".." in relativo.parts or relativo.as_posix() != nome:
            raise ValueError("caminho de inventário inválido")
        caminho = pacote / relativo
        for parte in (caminho, *caminho.parents):
            if parte == pacote:
                break
            if parte.is_symlink():
                raise ValueError("symlink no pacote não permitido")
        if not caminho.is_file() or pacote not in caminho.resolve().parents:
            raise ValueError(f"arquivo divergente: {nome}")
        conteudo = caminho.read_bytes()
        if _sha(conteudo) != esperado:
            raise ValueError(f"arquivo divergente: {nome}")
        verificados[nome] = conteudo
    esperados = [
        ("manifesto_treino", "manifesto_treino.json"),
        ("manifesto_dev", "manifesto_desenvolvimento.json"),
    ]
    if "manifesto_dev_calibracao" in inventario or "manifesto_dev_calibracao.json" in arquivos:
        esperados.append(("manifesto_dev_calibracao", "manifesto_dev_calibracao.json"))
    for campo, nome in esperados:
        if nome not in arquivos or inventario.get(campo) != nome or inventario.get(campo + "_sha256") != arquivos[nome]:
            raise ValueError("manifesto divergente no inventário")
    original = verificados.get("config_treino.json")
    if original is None:
        raise ValueError("configuração ausente do inventário")
    config = json.loads(original)
    if config.get("versao_contrato") == "2.0.0" and "manifesto_dev_calibracao" not in inventario:
        raise ValueError("K5 exige manifesto dev_calibracao separado")
    modelo_original = config["modelo"]
    snapshot = trabalho.resolve() / "snapshot"
    config["modelo"] = str(snapshot / "modelo")
    derivada = (json.dumps(config, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    trabalho.mkdir(parents=True, exist_ok=True)
    for nome, conteudo in verificados.items():
        destino = snapshot / nome
        destino.parent.mkdir(parents=True, exist_ok=True)
        with destino.open("xb") as arquivo:
            arquivo.write(conteudo)
        destino.chmod(0o444)
    with (trabalho / "config_offline.json").open("xb") as arquivo:
        arquivo.write(derivada)
    comando = [sys.executable, "-u", "-m", "experiments.dataset_analitico.treinar_nlu_cli",
               "--base", str(snapshot / "dados"), "--manifesto-treino", str(snapshot / "manifesto_treino.json"),
               "--manifesto-dev", str(snapshot / "manifesto_desenvolvimento.json"),
               "--sha256-manifesto-treino", inventario["manifesto_treino_sha256"],
               "--sha256-manifesto-dev", inventario["manifesto_dev_sha256"],
               "--config", str(trabalho.resolve() / "config_offline.json"),
               "--saida", str(trabalho.resolve() / "saida")]
    if "manifesto_dev_calibracao" in inventario:
        comando.extend([
            "--manifesto-dev-calibracao", str(snapshot / "manifesto_dev_calibracao.json"),
            "--sha256-manifesto-dev-calibracao", inventario["manifesto_dev_calibracao_sha256"],
        ])
    treino = comando + ["--autorizacao-treino", "SIM", "--autoriza-gpu"] if (
        autorizacao_treino == "SIM" and autoriza_gpu is True
    ) else None
    ambiente = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "PYTHONPATH": str(snapshot / "codigo"),
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "PYDEVD_DISABLE_FILE_VALIDATION": "1",
    }
    if autoriza_gpu is True:
        ambiente["CUDA_VISIBLE_DEVICES"] = "0"
    registro = {"sha256_inventario": sha256_inventario, "sha256_config_original": _sha(original),
                "sha256_config_offline": _sha(derivada), "modelo_original": modelo_original,
                "modelo_local": config["modelo"], "revisao_original": config["revisao"],
                "sha256_pesos": arquivos["modelo/model.safetensors"],
                "sha256_tokenizer": arquivos["modelo/tokenizer.json"]}
    with (trabalho / "registro_derivacao.json").open("x", encoding="utf-8") as arquivo:
        json.dump(registro, arquivo, ensure_ascii=False, indent=2)
        arquivo.write("\n")
    return {**registro, "comando_preflight": comando + ["--preflight"], "comando_treino": treino,
            "ambiente": ambiente}
