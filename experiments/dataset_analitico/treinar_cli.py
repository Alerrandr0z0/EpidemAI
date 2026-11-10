"""Executa o treinamento experimental do DeBERTinha a partir dos exports."""
import argparse
import importlib.metadata
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .treino_debertinha import DECISOES, ClassificadorBlocos, carregar_particao, executar_treinamento

MODELO = "sagui-nlp/debertinha-ptbr-xsmall"
REVISAO = "f15ef7e1998ba249d1ec5e52a70a59903f984baa"


def configurar_reprodutibilidade(semente: int) -> None:
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semente)


def versoes() -> dict:
    resultado = {"python": platform.python_version(), "torch": torch.__version__}
    for pacote in ("transformers", "accelerate", "numpy"):
        try:
            resultado[pacote] = importlib.metadata.version(pacote)
        except importlib.metadata.PackageNotFoundError:
            resultado[pacote] = None
    return resultado


def principal(args: argparse.Namespace) -> dict:
    modo = getattr(args, "modo", "enunciado")
    for parte, esperado in (("treino", args.sha256_treino), ("desenvolvimento", args.sha256_desenvolvimento)):
        carregar_particao(args.exports, parte, modo=modo, sha256_esperado=esperado)
    configurar_reprodutibilidade(args.semente)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    inicio = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.modelo, revision=args.revisao, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(args.modelo, revision=args.revisao, trust_remote_code=False)
    dropout = getattr(args, "dropout", 0.1)
    modelo = ClassificadorBlocos(encoder, dimensao=encoder.config.hidden_size, classes=len(DECISOES), dropout=dropout)
    relatorio = executar_treinamento(
        args.exports, args.saida, tokenizer, modelo, dispositivo,
        epocas=args.epocas, limite=args.limite, taxa=args.taxa, balancear=args.balancear,
        modo=getattr(args, "modo", "enunciado"),
        acumulacao=getattr(args, "acumulacao", 1),
        lr_encoder=getattr(args, "lr_encoder", None),
        lr_cabeca=getattr(args, "lr_cabeca", None),
        sha256_treino=args.sha256_treino,
        sha256_desenvolvimento=args.sha256_desenvolvimento,
    )
    relatorio.update({
        "modelo": args.modelo, "revisao": args.revisao, "semente": args.semente,
        "dispositivo": str(dispositivo), "versoes": versoes(),
        "duracao_segundos": time.monotonic() - inicio,
        "pico_memoria_bytes": torch.cuda.max_memory_allocated() if dispositivo.type == "cuda" else None,
    })
    (args.saida / "metricas.json").write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    return relatorio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path)
    parser.add_argument("saida", type=Path)
    parser.add_argument("--sha256-treino", required=True, help="SHA-256 confiável do treino.jsonl")
    parser.add_argument("--sha256-desenvolvimento", required=True, help="SHA-256 confiável do desenvolvimento.jsonl")
    parser.add_argument("--modelo", default=MODELO)
    parser.add_argument("--revisao", default=REVISAO)
    parser.add_argument("--epocas", type=int, default=5)
    parser.add_argument("--limite", type=int, default=512)
    parser.add_argument("--taxa", type=float, default=0.0001)
    parser.add_argument("--semente", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Permite execução local em CPU")
    parser.add_argument("--balancear", action="store_true", help="Pondera classes pela frequência no treino")
    parser.add_argument("--modo", default="enunciado", choices=["enunciado", "integral"], help="Formatação da entrada")
    parser.add_argument("--acumulacao", type=int, default=1, help="Passos de acumulação de gradientes")
    parser.add_argument("--lr-encoder", type=float, default=None, help="Taxa de aprendizado do encoder")
    parser.add_argument("--lr-cabeca", type=float, default=None, help="Taxa de aprendizado da cabeça")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout antes da cabeça linear")
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    relatorio = principal(args)
    print(json.dumps({k: relatorio[k] for k in ("dispositivo", "epocas", "duracao_segundos")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
