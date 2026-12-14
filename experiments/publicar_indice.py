"""Build → validação → benchmark AB/BA → publicação de índice."""
from __future__ import annotations

import argparse
import io
import os
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path

from avaliar import Variant, executar_variantes
from epidemai.rag.indexacao.indexar import IndexBuildLock, publicar_candidato, validar_candidato

HISTORICAL_COMMIT = "fe9c9ab233ff3035ebbc8996e455c844eda61d86"


def _snapshot_historico(diretorio: Path) -> Path:
    """Extrai somente fontes da revisão do baseline; não altera o checkout."""
    arquivo = subprocess.run(
        ["git", "archive", HISTORICAL_COMMIT, "src/epidemai"],
        check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(arquivo), mode="r:") as tar:
        tar.extractall(diretorio, filter="data")
    return diretorio / "src"


def _controle_legado(controle: Path) -> bool:
    if not controle.exists():
        return False
    con = sqlite3.connect(f"file:{controle}?mode=ro", uri=True)
    try:
        return con.execute("SELECT COUNT(*) FROM sqlite_master "
                           "WHERE type='table' AND name='index_meta'").fetchone()[0] == 0
    finally:
        con.close()


def _build(docs: Path, candidato: Path, cache_dir: Path) -> None:
    env = os.environ.copy()
    env["EPIDEMAI_CACHE"] = str(cache_dir)
    subprocess.run([sys.executable, "-m", "epidemai.rag.indexacao.indexar", "build",
                    "--docs", str(docs), "--output", str(candidato),
                    "--precomputar-embeddings"], check=True, env=env)


def _benchmark(controle: Path, candidato: Path, gabarito: Path, cache_dir: Path) -> dict:
    # Cada índice usa exatamente o mesmo motor padrão em subprocesso limpo.
    with tempfile.TemporaryDirectory(prefix="epidemai-controle-", dir="/tmp/opencode") as tmp:
        historico = _snapshot_historico(Path(tmp)) if _controle_legado(controle) else None
        relatorio = executar_variantes(
            [Variant("controle", controle, motor="default", historical_source=historico,
                     historical_commit=HISTORICAL_COMMIT if historico else None),
             Variant("candidato", candidato, motor="default")],
            4, gabarito=gabarito,
            cache_dir=cache_dir,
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
