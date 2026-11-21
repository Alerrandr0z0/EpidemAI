"""Prepara montagem local de preflight; não envia nem autoriza treinamento."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from .treinar_nlu_cli import _ler_manifesto, _papeis, preflight, validar_config

_RUNTIME = (
    "__init__.py", "contrato_nlu_unificado.py", "canon_trecho_nlu.py", "grafos_nlu.py",
    "decodificacao_nlu.py", "pedidos_mistos.py", "modelo_nlu.py", "tokens_nlu.py",
    "inferencia_nlu.py", "resolucao_mista.py",
)
_CODIGO = (
    "__init__.py", "treinar_nlu_cli.py", "reserva_nlu.py",
    "treino_nlu.py", "ciclo_nlu.py",
    "avaliacao_nlu_unificado.py", "precisao_avaliacao.py", "ponte_kaggle_nlu.py",
)
_MODELO = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
           "vocab.txt", "spm.model", "model.safetensors", "pytorch_model.bin")
_CONFIG = {"modelo", "revisao", "epocas", "taxa", "acumulacao", "limite", "orcamento_tokens",
           "semente", "candidatos_limiares"}
_CONFIG_OPCIONAL = {
    "taxa_cabecas",
    "weight_decay",
    "jitter_spans",
    "pesos_perda",
    "pesos_classes_bio",
    "pesos_classes_decisao",
    "label_smoothing_decisao",
    "label_smoothing_dependencia",
    "pos_weight_dependencia",
    "clip_grad_norm",
    "warmup_proporcao",
    "decaimento_cosseno",
    "cabecas_v5",
    "cabecas_v6",
    "usar_crf",
    "decodificacao_dag",
    "absorver_spans_ponte",
    "fallback_por_componente",
    "p_spans_previstos",
    "epoca_inicio_spans_previstos",
    "paciencia_epocas",
    "encoder_dropout",
    "tamanho_lote",
    "amp",
    "versao_contrato",
    "classes_decisao",
    "calibracao_seletiva",
    "revisao_tokenizer",
}


def _sha(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()


def _ler_regular(caminho: Path) -> bytes:
    if caminho.is_symlink() or not caminho.is_file() or caminho.stat().st_nlink != 1:
        raise ValueError(f"arquivo ausente ou não regular: {caminho}")
    return caminho.read_bytes()


def _validar_entrada_dados_manifesto(base: Path, entrada: dict) -> None:
    if set(entrada) != {"papel", "caminho", "sha256", "ids", "familias"}:
        raise ValueError("metadados não permitidos no manifesto")
    nome = entrada.get("caminho")
    if not isinstance(nome, str) or any(
        termo in nome.lower() for termo in ("confirmatorio", "confirmatório", "quarentena", "reserva", "teste", ".env")
    ):
        raise ValueError("caminho reservado ou inválido")
    relativo = Path(nome)
    if relativo.is_absolute() or ".." in relativo.parts or relativo.suffix != ".jsonl":
        raise ValueError("caminho de dados inválido")
    atual = base
    for parte in relativo.parts:
        atual = atual / parte
        if atual.is_symlink():
            raise ValueError("symlink em dados não permitido")


def _validar_manifestos_pacote(
    base: Path,
    manifesto_treino: Path,
    sha256_manifesto_treino: str,
    manifesto_dev: Path,
    sha256_manifesto_dev: str,
    *,
    manifesto_dev_calibracao: Path | None = None,
    sha256_manifesto_dev_calibracao: str | None = None,
) -> dict[str, tuple[dict, Path]]:
    manifests = {
        "treino": (_ler_manifesto(Path(manifesto_treino), sha256_manifesto_treino), Path(manifesto_treino)),
        "desenvolvimento": (_ler_manifesto(Path(manifesto_dev), sha256_manifesto_dev), Path(manifesto_dev)),
    }
    if manifesto_dev_calibracao is not None or sha256_manifesto_dev_calibracao is not None:
        if manifesto_dev_calibracao is None or sha256_manifesto_dev_calibracao is None:
            raise ValueError("manifesto_dev_calibracao e sha256_manifesto_dev_calibracao devem ser fornecidos juntos")
        manifests["dev_calibracao"] = (
            _ler_manifesto(Path(manifesto_dev_calibracao), sha256_manifesto_dev_calibracao),
            Path(manifesto_dev_calibracao),
        )
    for papel, (manifesto, _) in manifests.items():
        papel_esperado = "desenvolvimento" if papel == "dev_calibracao" else papel
        if set(manifesto) != {"versao", "arquivos"} or _papeis(manifesto) != {papel_esperado}:
            raise ValueError("manifesto contém papel ou metadados incompatíveis")
        for entrada in manifesto["arquivos"]:
            _validar_entrada_dados_manifesto(base, entrada)
    return manifests


def _coletar_arquivos_dados(
    base: Path,
    manifests: dict[str, tuple[dict, Path]],
    *,
    sha256_manifesto_treino: str,
    sha256_manifesto_dev: str,
    sha256_manifesto_dev_calibracao: str | None = None,
) -> dict[str, bytes]:
    hashes = {
        "treino": sha256_manifesto_treino,
        "desenvolvimento": sha256_manifesto_dev,
    }
    if sha256_manifesto_dev_calibracao is not None:
        hashes["dev_calibracao"] = sha256_manifesto_dev_calibracao
    arquivos: dict[str, bytes] = {}
    for papel, (manifesto, origem) in manifests.items():
        mbytes = _ler_regular(origem)
        if _sha(mbytes) != hashes[papel]:
            raise ValueError("hash do manifesto alterado")
        arquivos[f"manifesto_{papel}.json"] = mbytes
        for entrada in manifesto["arquivos"]:
            dados = _ler_regular(base / entrada["caminho"])
            if _sha(dados) != entrada["sha256"]:
                raise ValueError("hash dos dados alterado")
            nome = "dados/" + entrada["caminho"]
            if nome in arquivos:
                raise ValueError("caminho de dados duplicado")
            arquivos[nome] = dados
    return arquivos


def _coletar_arquivos_modelo_e_codigo(modelo: Path) -> dict[str, bytes]:
    if modelo.is_symlink() or not modelo.is_dir():
        raise ValueError("diretório de modelo inválido")
    presentes = {nome for nome in _MODELO if (modelo / nome).exists()}
    if not {"config.json", "tokenizer.json"} <= presentes or not ({"model.safetensors", "pytorch_model.bin"} & presentes):
        raise ValueError("modelo ou tokenizer incompleto")
    arquivos = {"modelo/" + nome: _ler_regular(modelo / nome) for nome in sorted(presentes)}
    diretorio = Path(__file__).resolve().parent
    arquivos["codigo/experiments/__init__.py"] = b""
    arquivos["codigo/epidemai/__init__.py"] = b""
    runtime = diretorio.parents[1] / "src" / "epidemai" / "nlu"
    for nome in _RUNTIME:
        arquivos[f"codigo/epidemai/nlu/{nome}"] = _ler_regular(runtime / nome)
    for nome in _CODIGO:
        arquivos[f"codigo/experiments/dataset_analitico/{nome}"] = _ler_regular(diretorio / nome)
    arquivos["kaggle_unificado.ipynb"] = _ler_regular(diretorio / "kaggle_unificado.ipynb")
    return arquivos


def preparar_pacote_nlu(base: Path, *, manifesto_treino: Path, sha256_manifesto_treino: str,
                         manifesto_dev: Path, sha256_manifesto_dev: str, config: Path,
                         modelo: Path, destino: Path,
                         manifesto_dev_calibracao: Path | None = None,
                         sha256_manifesto_dev_calibracao: str | None = None) -> dict:
    """Empacota somente entradas declaradas e verifica preflight antes de gravar.

    O inventário detecta alterações, mas não autentica pesos, revisão, conteúdo
    semântico, autorização de upload ou custódia de reserva.
    """
    base, destino, modelo = Path(base), Path(destino), Path(modelo)
    if destino.exists() and (not destino.is_dir() or any(destino.iterdir())):
        raise ValueError("destino deve estar vazio")
    if destino.resolve() == base.resolve() or destino.resolve().is_relative_to(base.resolve()):
        raise ValueError("destino deve ficar fora da base")
    manifests = _validar_manifestos_pacote(
        base, manifesto_treino, sha256_manifesto_treino, manifesto_dev, sha256_manifesto_dev,
        manifesto_dev_calibracao=manifesto_dev_calibracao,
        sha256_manifesto_dev_calibracao=sha256_manifesto_dev_calibracao,
    )
    config_bytes = _ler_regular(Path(config))
    config_obj = json.loads(config_bytes)
    if not isinstance(config_obj, dict) or not (_CONFIG <= set(config_obj) <= (_CONFIG | _CONFIG_OPCIONAL)):
        raise ValueError("configuração contém campos não permitidos")
    validar_config(config_obj)
    resumo = preflight(SimpleNamespace(
        base=base, manifesto_treino=manifesto_treino, manifesto_dev=manifesto_dev,
        sha256_manifesto_treino=sha256_manifesto_treino, sha256_manifesto_dev=sha256_manifesto_dev,
        manifesto_dev_calibracao=manifesto_dev_calibracao,
        sha256_manifesto_dev_calibracao=sha256_manifesto_dev_calibracao,
        config=config, saida=destino / "_saida_preflight", preflight=True,
        autorizacao_treino=None, autoriza_gpu=False,
    ))
    if resumo["hashes"]["config"] != _sha(config_bytes):
        raise ValueError("configuração alterada durante verificação")

    arquivos: dict[str, bytes] = {"config_treino.json": config_bytes}
    arquivos.update(_coletar_arquivos_dados(
        base, manifests,
        sha256_manifesto_treino=sha256_manifesto_treino,
        sha256_manifesto_dev=sha256_manifesto_dev,
        sha256_manifesto_dev_calibracao=sha256_manifesto_dev_calibracao,
    ))
    arquivos.update(_coletar_arquivos_modelo_e_codigo(modelo))
    inventario = {
        "manifesto_treino": "manifesto_treino.json", "manifesto_treino_sha256": sha256_manifesto_treino,
        "manifesto_dev": "manifesto_desenvolvimento.json", "manifesto_dev_sha256": sha256_manifesto_dev,
        **({
            "manifesto_dev_calibracao": "manifesto_dev_calibracao.json",
            "manifesto_dev_calibracao_sha256": sha256_manifesto_dev_calibracao,
        } if manifesto_dev_calibracao is not None else {}),
        "arquivos": {nome: _sha(dados) for nome, dados in sorted(arquivos.items())},
        "limite": "preflight local; não autentica modelo nem autoriza upload ou treino",
    }
    destino.mkdir(parents=True, exist_ok=True)
    for nome, dados in arquivos.items():
        caminho = destino / nome
        caminho.parent.mkdir(parents=True, exist_ok=True)
        with caminho.open("xb") as arquivo:
            arquivo.write(dados)
    with (destino / "inventario.json").open("xb") as arquivo:
        arquivo.write((json.dumps(inventario, ensure_ascii=False, indent=2) + "\n").encode())
    return inventario
