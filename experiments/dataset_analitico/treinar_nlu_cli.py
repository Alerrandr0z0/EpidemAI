"""CLI experimental de treino conjunto, com preflight antes de carregar pesos.

Não autoriza treino por si: exige ``--autorizacao-treino SIM`` e manifestos
de treino/desenvolvimento sem qualquer entrada confirmatória.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from .contrato_nlu_unificado import AnotacaoNLU
from .decodificacao_nlu import LimiaresNLU
from .reserva_nlu import verificar_manifesto
from .treino_nlu import validar_pesos_perda

PAPEIS = ("treino", "desenvolvimento", "confirmatorio")


def _texto(valor) -> bool:
    return isinstance(valor, str) and bool(valor.strip())


def _numero_finito(valor) -> bool:
    return not isinstance(valor, bool) and isinstance(valor, (int, float)) and math.isfinite(valor)


def validar_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("configuração deve ser objeto")
    for campo in ("modelo", "revisao"):
        if not _texto(config.get(campo)):
            raise ValueError(f"configuração sem {campo}")
    for campo, minimo in (("epocas", 1), ("acumulacao", 1), ("limite", 3), ("orcamento_tokens", 1), ("semente", 0)):
        valor = config.get(campo)
        if isinstance(valor, bool) or not isinstance(valor, int) or valor < minimo:
            raise ValueError(f"configuração inválida em {campo}")
    taxa = config.get("taxa")
    if not _numero_finito(taxa) or taxa <= 0:
        raise ValueError("configuração inválida em taxa")
    if "taxa_cabecas" in config:
        taxa_cabecas = config["taxa_cabecas"]
        if not _numero_finito(taxa_cabecas) or taxa_cabecas <= 0:
            raise ValueError("configuração inválida em taxa_cabecas")
    if "weight_decay" in config:
        weight_decay = config["weight_decay"]
        if not _numero_finito(weight_decay) or weight_decay < 0:
            raise ValueError("configuração inválida em weight_decay")
    if "jitter_spans" in config:
        jitter_spans = config["jitter_spans"]
        if not _numero_finito(jitter_spans) or not 0.0 <= jitter_spans < 1.0:
            raise ValueError("configuração inválida em jitter_spans")
    if "pesos_perda" in config:
        try:
            validar_pesos_perda(config["pesos_perda"], exigir_nao_vazio=True)
        except ValueError as exc:
            raise ValueError("configuração inválida em pesos_perda") from exc
    for campo, esperado in (("pesos_classes_bio", 3), ("pesos_classes_decisao", 4)):
        if campo in config:
            valores = config[campo]
            if (
                not isinstance(valores, (list, tuple))
                or len(valores) != esperado
                or any(not _numero_finito(v) or v <= 0 for v in valores)
            ):
                raise ValueError(f"configuração inválida em {campo}")
    if "label_smoothing_decisao" in config:
        ls = config["label_smoothing_decisao"]
        if not _numero_finito(ls) or not 0.0 <= ls < 1.0:
            raise ValueError("configuração inválida em label_smoothing_decisao")
    for campo in ("pos_weight_dependencia", "clip_grad_norm"):
        if campo in config:
            val = config[campo]
            if not _numero_finito(val) or val <= 0:
                raise ValueError(f"configuração inválida em {campo}")
    if "warmup_proporcao" in config:
        wp = config["warmup_proporcao"]
        if not _numero_finito(wp) or not 0.0 <= wp <= 0.5:
            raise ValueError("configuração inválida em warmup_proporcao")
    if "decaimento_cosseno" in config and not isinstance(config["decaimento_cosseno"], bool):
        raise ValueError("configuração inválida em decaimento_cosseno")
    candidatos = config.get("candidatos_limiares")
    if not isinstance(candidatos, list) or not candidatos:
        raise ValueError("configuração sem candidatos de limiares")
    try:
        [LimiaresNLU.model_validate(candidato) for candidato in candidatos]
    except Exception as exc:
        raise ValueError("candidato de limiar inválido") from exc


def _ler_manifesto(caminho: Path, sha_esperado: str) -> dict:
    conteudo = Path(caminho).read_bytes()
    if not _texto(sha_esperado) or hashlib.sha256(conteudo).hexdigest() != sha_esperado:
        raise ValueError(f"manifesto com hash divergente: {caminho}")
    try:
        manifesto = json.loads(conteudo)
    except json.JSONDecodeError as exc:
        raise ValueError(f"manifesto inválido: {caminho}") from exc
    if not isinstance(manifesto, dict):
        raise ValueError("manifesto deve ser objeto")
    return manifesto


def _papeis(manifesto: dict) -> set[str]:
    arquivos = manifesto.get("arquivos")
    if not isinstance(arquivos, list):
        raise ValueError("manifesto sem lista de arquivos")
    return {entrada.get("papel") for entrada in arquivos if isinstance(entrada, dict)}


def preflight(args) -> dict:
    """Valida config, hashes, papéis e separação sem carregar modelo."""
    config_bytes = Path(args.config).read_bytes()
    config = json.loads(config_bytes)
    validar_config(config)

    manifestos = {
        "treino": _ler_manifesto(Path(args.manifesto_treino), args.sha256_manifesto_treino),
        "desenvolvimento": _ler_manifesto(Path(args.manifesto_dev), args.sha256_manifesto_dev),
    }
    for papel, manifesto in manifestos.items():
        if _papeis(manifesto) != {papel}:
            raise ValueError(f"manifesto de {papel} contém papel incompatível")

    caminhos = {
        papel: verificar_manifesto(Path(args.base), manifesto, papel=papel)
        for papel, manifesto in manifestos.items()
    }

    familias = {"treino": set(), "desenvolvimento": set()}
    ids = {"treino": set(), "desenvolvimento": set()}
    for papel, manifesto in manifestos.items():
        for entrada in manifesto["arquivos"]:
            familias[papel].update(entrada["familias"])
            ids[papel].update(entrada["ids"])
    if familias["treino"] & familias["desenvolvimento"]:
        raise ValueError("família cruza treino e desenvolvimento")
    if ids["treino"] & ids["desenvolvimento"]:
        raise ValueError("ID cruza treino e desenvolvimento")

    # Usar snapshots dos mesmos bytes verificados, não reabrir dados após carregar o modelo.
    anotacoes = {}
    for papel, manifesto in manifestos.items():
        registros = []
        for caminho, entrada in zip(caminhos[papel], manifesto["arquivos"], strict=True):
            conteudo = caminho.read_bytes()
            if hashlib.sha256(conteudo).hexdigest() != entrada["sha256"]:
                raise ValueError("dados alterados durante preflight")
            lote = [AnotacaoNLU.model_validate(json.loads(linha)) for linha in conteudo.splitlines() if linha.strip()]
            if (len({a.id for a in lote}) != len(lote) or {a.id for a in lote} != set(entrada["ids"])
                    or {a.familia_id for a in lote} != set(entrada["familias"])):
                raise ValueError("metadados do manifesto divergem do conteúdo")
            registros.extend(lote)
        anotacoes[papel] = registros
    saida = Path(args.saida)
    if saida.exists() and (not saida.is_dir() or any(saida.iterdir())):
        raise ValueError("diretório de saída deve estar vazio ou não existir")

    return {
        "preflight": bool(getattr(args, "preflight", False)),
        "autorizado": getattr(args, "autorizacao_treino", None) == "SIM",
        "config": config,
        "saida": str(args.saida),
        "treino": [str(caminho) for caminho in caminhos["treino"]],
        "desenvolvimento": [str(caminho) for caminho in caminhos["desenvolvimento"]],
        "_anotacoes": anotacoes,
        "hashes": {"manifesto_treino": args.sha256_manifesto_treino,
                   "manifesto_dev": args.sha256_manifesto_dev,
                    "config": hashlib.sha256(config_bytes).hexdigest()},
        "autoriza_gpu": getattr(args, "autoriza_gpu", False) is True,
    }


def principal(args, *, carregador=None, treinador=None):
    resumo = preflight(args)
    if resumo["preflight"]:
        return resumo
    if not resumo["autorizado"]:
        raise ValueError("treino exige autorização específica (--autorizacao-treino SIM)")
    carregador = carregador or _carregar_modelo
    treinador = treinador or _treinar
    return treinador(resumo, carregador)


def _carregar_modelo(config: dict):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config["modelo"], revision=config["revisao"], use_fast=True,
    )
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("tokenizer fast com offsets é obrigatório")
    encoder = AutoModel.from_pretrained(
        config["modelo"], revision=config["revisao"], trust_remote_code=False,
    )
    return tokenizer, encoder


def _treinar(resumo: dict, carregador) -> dict:
    import random
    import numpy as np
    import torch

    from .modelo_nlu import ModeloNLU
    from .ciclo_nlu import ajustar_nlu
    from .treino_nlu import montar_exemplo

    config = resumo["config"]
    random.seed(config["semente"])
    np.random.seed(config["semente"] % (2**32))
    torch.manual_seed(config["semente"])
    tokenizer, encoder = carregador(config)
    modelo = ModeloNLU(encoder, dimensao=encoder.config.hidden_size)
    dispositivo = torch.device("cuda" if resumo["autoriza_gpu"] and torch.cuda.is_available() else "cpu")
    modelo.to(dispositivo)

    exemplos = {}
    for papel in ("treino", "desenvolvimento"):
        anotacoes = resumo["_anotacoes"][papel]
        exemplos[papel] = [
            montar_exemplo(
                anotacao, tokenizer,
                limite=config["limite"], orcamento_tokens=config["orcamento_tokens"],
            )
            for anotacao in anotacoes
        ]

    return ajustar_nlu(modelo, exemplos["treino"], exemplos["desenvolvimento"],
                       config=config, saida=Path(resumo["saida"]), hashes=resumo["hashes"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--manifesto-treino", type=Path, required=True)
    parser.add_argument("--manifesto-dev", type=Path, required=True)
    parser.add_argument("--sha256-manifesto-treino", required=True)
    parser.add_argument("--sha256-manifesto-dev", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--autorizacao-treino", default=None)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--autoriza-gpu", action="store_true")
    args = parser.parse_args()
    resultado = principal(args)
    print(json.dumps({k: v for k, v in resultado.items() if not k.startswith("_")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
