"""Build → validação → benchmark AB/BA → publicação de índice."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import uuid
from pathlib import Path

from avaliar import Variant, executar_variantes
from epidemai.indexar import IndexBuildLock, publicar_candidato, validar_candidato


def _build(docs: Path, candidato: Path, cache_dir: Path) -> None:
    env = os.environ.copy()
    env["EPIDEMAI_CACHE"] = str(cache_dir)
    subprocess.run([sys.executable, "-m", "epidemai.indexar", "build",
                    "--docs", str(docs), "--output", str(candidato),
                    "--precomputar-embeddings"], check=True, env=env)


def _benchmark(controle: Path, candidato: Path, gabarito: Path, cache_dir: Path) -> dict:
    # Cada índice usa exatamente o mesmo motor padrão em subprocesso limpo.
    relatorio = executar_variantes(
        [Variant("controle", controle, motor="default"),
         Variant("candidato", candidato, motor="default")],
        4, gabarito=gabarito,
        assinaturas=Path("data/sweep/baseline_trace_2026-11-02.json"),
        saida=Path("data/sweep/contextual_candidate_2026-11-02.json"),
    )
    identidades = [r["indice"].get("corpus_hash")
                   for r in relatorio["variantes"]["candidato"]]
    if not identidades or len(set(identidades)) != 1 or not identidades[0]:
        raise ValueError("benchmark não comprova identidade única do candidato")
    relatorio["candidate_hash"] = identidades[0]
    return relatorio


def run(docs: Path, destino: Path, gabarito: Path, cache_dir: Path) -> int:
    """Nenhuma exceção anterior ao replace altera o índice vigente."""
    candidato = destino.with_name(f".{destino.name}.candidate-{uuid.uuid4().hex}")
    with IndexBuildLock(destino):
        try:
            _build(docs, candidato, cache_dir)
            identidade = validar_candidato(candidato)
            resultado = _benchmark(destino, candidato, gabarito, cache_dir)
            if resultado.get("complete") is not True or resultado.get("gate", {}).get("status") != "pass":
                raise ValueError("benchmark não aprovou a publicação")
            if resultado.get("candidate_hash") != identidade.corpus_hash:
                raise ValueError("hash benchmarkado difere do candidato")
            if validar_candidato(candidato).corpus_hash != identidade.corpus_hash:
                raise ValueError("candidato mudou após o benchmark")
            publicar_candidato(candidato, destino)
        finally:
            candidato.unlink(missing_ok=True)
    print("Índice publicado. Reinicie o serviço para carregar o novo corpus.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--gabarito", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    args = ap.parse_args()
    sys.exit(run(args.docs, args.db, args.gabarito, args.cache))
