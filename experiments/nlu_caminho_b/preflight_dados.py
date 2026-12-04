"""Checagens necessárias, mas não suficientes, para os dados da etapa 5."""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path


def _normalizar(texto: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", texto).casefold().split())


def verificar_dados(treino: list[dict], dev: list[dict]) -> list[str]:
    erros = []
    if len(dev) != 150:
        erros.append("dev_tamanho_incorreto")
    todos = treino + dev
    ids = [item["id"] for item in todos]
    if len(ids) != len(set(ids)):
        erros.append("ids_duplicados")
    textos_treino = [_normalizar(item["entrada"]["pergunta"]) for item in treino]
    textos_dev = [_normalizar(item["entrada"]["pergunta"]) for item in dev]
    novos = [
        texto for item, texto in zip(treino, textos_treino, strict=True)
        if item["id"].startswith("cb_trn_")
    ]
    if len(novos) != len(set(novos)):
        erros.append("adicoes_texto_duplicado")
    if set(textos_treino) & set(textos_dev):
        erros.append("treino_dev_texto_compartilhado")
    quantitativos = [
        item
        for item in dev
        if item.get("familia_id") == "dev_b_exec_inedito"
        and len(item.get("componentes", [])) == 1
        and item["componentes"][0].get("decisao") == "executar"
        and item.get("entrada", {}).get("pergunta", "").strip()
    ]
    if len(quantitativos) < 40:
        erros.append("dev_quantitativo_insuficiente")
    return erros


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--treino", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    args = parser.parse_args()
    treino = [json.loads(linha) for linha in args.treino.read_text().splitlines() if linha.strip()]
    dev = [json.loads(linha) for linha in args.dev.read_text().splitlines() if linha.strip()]
    erros = verificar_dados(treino, dev)
    print(json.dumps({"erros": erros, "aprovacao_integral": False}, ensure_ascii=False))
    return int(bool(erros))


if __name__ == "__main__":
    raise SystemExit(main())
