"""Contrato de identidade do índice, sem modelos ou arquivos externos."""
from __future__ import annotations

import sqlite3

import pytest

from epidemai.rag.contrato_indice import (
    IndexIdentity,
    IndexIncompativel,
    calcular_corpus_hash,
    gravar_identidade,
    ler_identidade,
    validar_indice,
)


def _banco():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, texto TEXT)")
    db.execute("INSERT INTO chunks VALUES (1, 'texto')")
    return db


def _identidade():
    return IndexIdentity(
        schema_version=1,
        context_format_version=1,
        created_at_utc="2026-11-02T00:00:00Z",
        corpus_hash=calcular_corpus_hash([(1, "texto")]),
        chunk_count=1,
        embedding_model=None,
        embedding_revision=None,
        embed_max_length=None,
    )


def test_hash_usa_framing_e_sha256_completo():
    primeiro = calcular_corpus_hash([(1, "ab"), (2, "c")])
    segundo = calcular_corpus_hash([(1, "a"), (2, "bc")])
    assert len(primeiro) == 64
    assert primeiro != segundo


def test_singleton_valido_e_hash_do_corpus_sao_verificados():
    db = _banco()
    identidade = _identidade()
    gravar_identidade(db, identidade)
    assert ler_identidade(db) == identidade
    assert validar_indice(db, validar_contexto=False) == identidade


def test_ausencia_de_metadata_e_rejeitada():
    with pytest.raises(IndexIncompativel):
        ler_identidade(_banco())


@pytest.mark.parametrize(
    "alteracao",
    [
        "UPDATE index_meta SET corpus_hash='invalido'",
        "UPDATE index_meta SET schema_version=2",
        "UPDATE index_meta SET context_format_version=2",
        "UPDATE index_meta SET created_at_utc='ontem'",
    ],
)
def test_metadata_malformada_ou_versao_futura_e_rejeitada(alteracao):
    db = _banco()
    gravar_identidade(db, _identidade())
    db.execute(alteracao)
    with pytest.raises(IndexIncompativel):
        ler_identidade(db)


def test_duas_linhas_de_metadata_sao_rejeitadas_mesmo_em_tabela_sem_constraint():
    db = _banco()
    db.execute("CREATE TABLE index_meta (id, schema_version, context_format_version, "
               "created_at_utc, corpus_hash, chunk_count, embedding_model, "
               "embedding_revision, embed_max_length)")
    identidade = _identidade()
    valores = (1, identidade.schema_version, identidade.context_format_version,
               identidade.created_at_utc, identidade.corpus_hash,
               identidade.chunk_count, None, None, None)
    db.executemany("INSERT INTO index_meta VALUES (?,?,?,?,?,?,?,?,?)", [valores, valores])
    with pytest.raises(IndexIncompativel):
        ler_identidade(db)


def test_hash_divergente_do_corpus_e_rejeitado():
    db = _banco()
    gravar_identidade(db, _identidade())
    db.execute("UPDATE chunks SET texto='modificado'")
    with pytest.raises(IndexIncompativel):
        validar_indice(db, validar_contexto=False)


def test_quick_check_que_reporta_correcao_necessaria_e_rejeitado():
    class BancoCorrompido:
        def execute(self, sql, *args):
            assert sql == "PRAGMA quick_check"
            return iter([("database disk image is malformed",)])

    with pytest.raises(IndexIncompativel):
        validar_indice(BancoCorrompido(), validar_contexto=False)


def test_validar_indice_encapsula_attribute_error_quando_texto_e_null():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, texto TEXT)")
    db.execute("INSERT INTO chunks VALUES (1, NULL)")
    db.execute("""CREATE TABLE index_meta (
        id INTEGER PRIMARY KEY, schema_version INTEGER, context_format_version INTEGER,
        created_at_utc TEXT, corpus_hash TEXT, chunk_count INTEGER, embedding_model TEXT,
        embedding_revision TEXT, embed_max_length INTEGER)""")
    db.execute("INSERT INTO index_meta VALUES (1, 1, 1, '2026-11-02T00:00:00Z', 'a'*64, 1, NULL, NULL, NULL)")
    with pytest.raises(IndexIncompativel):
        validar_indice(db, validar_contexto=False)


def test_runtime_recusa_indice_sem_metadata(tmp_path):
    from epidemai.core.config import Settings
    from epidemai.rag.recuperacao.retriever import Retriever

    caminho = tmp_path / "legado.db"
    db = sqlite3.connect(caminho)
    db.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, texto TEXT)")
    db.execute("INSERT INTO chunks VALUES (1, 'texto')")
    db.commit()
    db.close()

    with pytest.raises(IndexIncompativel):
        Retriever(Settings(index_db=caminho), carregar_modelo=False)
