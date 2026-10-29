"""Utilitários de banco de dados SQLite e proveniência de dados."""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
import datetime as dt
import hashlib
from pathlib import Path
import sqlite3
from typing import Iterator

from epidemai.config import settings

LIMIAR_DENOMINADOR_PEQUENO = 20
LIMIAR_K_ANONIMATO = 5
LIMIAR_DIAS_DESATUALIZADO = 90


@dataclass(frozen=True)
class Proveniencia:
    caminho: str
    sha256: str
    snapshot_ate: str
    snapshot_epi_ate: str
    total_registros: int


_CACHE_PROVENIENCIA: dict[tuple[str, int, int], Proveniencia] = {}


def _sha256(caminho: Path) -> str:
    digest = hashlib.sha256()
    with caminho.open("rb") as fh:
        for bloco in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(bloco)
    return digest.hexdigest()


def obter_proveniencia(db_path: Path | str | None = None) -> Proveniencia:
    """Lê metadados e hash do snapshot (cacheado por caminho/mtime/tamanho)."""
    if db_path is None:
        db_path = settings.srag_db
    caminho = Path(db_path).expanduser().resolve()
    if not caminho.exists():
        raise FileNotFoundError(f"Snapshot SRAG não encontrado: {caminho}")
    stat = caminho.stat()
    chave = (str(caminho), stat.st_mtime_ns, stat.st_size)
    if chave in _CACHE_PROVENIENCIA:
        return _CACHE_PROVENIENCIA[chave]

    uri = f"file:{caminho}?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=5.0) as conn:
        conn.execute("PRAGMA query_only = ON")
        row = conn.execute(
            "SELECT COUNT(*), MAX(DT_NOTIFIC), MAX(DT_SIN_PRI) FROM casos_srag"
        ).fetchone()
    if row is None:
        raise ValueError("Snapshot sem tabela casos_srag")
    prov = Proveniencia(
        caminho=str(caminho),
        sha256=_sha256(caminho),
        snapshot_ate=row[1] or "",
        snapshot_epi_ate=row[2] or "",
        total_registros=int(row[0] or 0),
    )
    _CACHE_PROVENIENCIA[chave] = prov
    return prov


@contextmanager
def conectar_readonly(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    if db_path is None:
        db_path = settings.srag_db
    caminho = Path(db_path).expanduser().resolve()
    uri = f"file:{caminho}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    try:
        yield conn
    finally:
        conn.close()


_conectar_readonly = conectar_readonly


def aviso(codigo: str, detalhe: str | None = None) -> dict[str, str]:
    res = {"codigo": codigo}
    if detalhe:
        res["detalhe"] = detalhe
    return res


_aviso = aviso


def anos_incompletos(snapshot_epi_ate: str) -> set[int]:
    try:
        limite = dt.date.fromisoformat(snapshot_epi_ate)
    except ValueError:
        return set()
    if limite < dt.date(limite.year, 12, 31):
        return {limite.year}
    return set()


_anos_incompletos = anos_incompletos


__all__ = [
    "LIMIAR_DENOMINADOR_PEQUENO",
    "LIMIAR_DIAS_DESATUALIZADO",
    "LIMIAR_K_ANONIMATO",
    "Proveniencia",
    "_CACHE_PROVENIENCIA",
    "_anos_incompletos",
    "_aviso",
    "_conectar_readonly",
    "_sha256",
    "anos_incompletos",
    "aviso",
    "conectar_readonly",
    "obter_proveniencia",
]
