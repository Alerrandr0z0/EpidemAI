"""Validação e materialização offline; nunca inicia treinamento."""
import argparse
import json
from collections import Counter
from pathlib import Path

from .contratos import Evidencia, Exemplo, Familia, Fonte
from .particoes import motivos_bloqueio, particionar
from .validacao import validar_corpus


def _jsonl(path, modelo):
    return [modelo.model_validate_json(linha) for linha in path.read_text().splitlines() if linha.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comando", choices=["validar", "materializar"])
    parser.add_argument("base", type=Path)
    parser.add_argument("--saida", type=Path)
    args = parser.parse_args()
    try:
        exemplos = _jsonl(args.base / "candidatos.jsonl", Exemplo)
        familias = _jsonl(args.base / "familias.jsonl", Familia)
        evidencias = _jsonl(args.base / "evidencias.jsonl", Evidencia)
        fontes = [Fonte.model_validate(f) for f in json.loads((args.base / "fontes.json").read_text())]
        validar_corpus(exemplos, familias, evidencias, fontes)
        partes = particionar(exemplos, familias, evidencias)
        relatorio = {
            "candidatos": len(exemplos),
            "categorias": dict(Counter(e.categoria for e in exemplos)),
            "particoes": {k: len(v) for k, v in partes.items()},
            "revisoes": dict(Counter(e.revisao.estado for e in exemplos)),
            "pendencias": dict(Counter(p for e in partes["quarentena"] for p in e.pendencias)),
            "bloqueios_por_id": {e.id: motivos_bloqueio(e, evidencias) for e in partes["quarentena"]},
            "aviso_execucao": "Partições aprovam alvos NLU documentais, não execução em snapshot local.",
            "aviso": "Validação estrutural não comprova correção semântica ou epidemiológica.",
        }
        if args.comando == "materializar":
            if args.saida is None:
                parser.error("materializar exige --saida")
            args.saida.mkdir(parents=True, exist_ok=False)
            for nome, itens in partes.items():
                (args.saida / f"{nome}.jsonl").write_text(
                    "".join(e.model_dump_json() + "\n" for e in itens), encoding="utf-8",
                )
            (args.saida / "relatorio.json").write_text(
                json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
        print(json.dumps(relatorio, ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Erro: {exc}\n")


if __name__ == "__main__":
    main()
