from collections.abc import Iterator
import sqlite3
from pathlib import Path

from epidemai.db_utils import (
    LIMIAR_DENOMINADOR_PEQUENO,
    LIMIAR_DIAS_DESATUALIZADO,
    LIMIAR_K_ANONIMATO,
    Proveniencia,
    anos_incompletos,
    aviso,
    conectar_readonly,
    obter_proveniencia,
)


def test_aviso_shape():
    assert aviso("x") == {"codigo": "x"}
    assert aviso("x", "d") == {"codigo": "x", "detalhe": "d"}


def test_limiar_k_anonimato():
    assert LIMIAR_K_ANONIMATO == 5


def test_limiares_definidos():
    assert LIMIAR_DENOMINADOR_PEQUENO == 20
    assert LIMIAR_DIAS_DESATUALIZADO == 90


def test_anos_incompletos_marca_borda_do_snapshot():
    assert anos_incompletos("2026-10-01") == {2026}
    assert anos_incompletos("2025-12-31") == set()
    assert anos_incompletos("invalido") == set()


def test_conectar_readonly_e_proveniencia(tmp_path: Path):
    db_file = tmp_path / "test.db"
    with sqlite3.connect(db_file) as conn:
        conn.execute("CREATE TABLE casos_srag (DT_NOTIFIC TEXT, DT_SIN_PRI TEXT)")
        conn.execute("INSERT INTO casos_srag VALUES ('2026-10-01', '2026-09-20')")
        conn.commit()

    with conectar_readonly(db_file) as conn:
        row = conn.execute("SELECT * FROM casos_srag").fetchone()
        assert row["DT_NOTIFIC"] == "2026-10-01"

    prov = obter_proveniencia(db_file)
    assert isinstance(prov, Proveniencia)
    assert prov.total_registros == 1
    assert prov.snapshot_ate == "2026-10-01"
    assert prov.snapshot_epi_ate == "2026-09-20"
    assert len(prov.sha256) == 64
