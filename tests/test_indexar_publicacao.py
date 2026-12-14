"""Candidato fechado, exclusão mútua e publicação do índice."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from epidemai.rag.indexacao import indexar
from epidemai.rag.contrato_indice import IndexIdentity, calcular_corpus_hash, gravar_identidade


def _candidato(path: Path):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, guide TEXT, capitulo TEXT, "
               "titulo TEXT, contexto TEXT, n_palavras INTEGER, texto TEXT)")
    ctx = indexar.montar_contexto("guia-teste", ["Dengue", "DIAGNÓSTICO"], {})
    db.execute("INSERT INTO chunks VALUES (1,?,?,?,?,?,?)", (
        "guia-teste", "Dengue", "DIAGNÓSTICO", ctx, 100, ctx + "\n\ncorpo"))
    rows = list(db.execute("SELECT id, texto FROM chunks"))
    gravar_identidade(db, IndexIdentity(1, 1, "2026-11-02T00:00:00Z",
                                       calcular_corpus_hash(rows), 1, None, None, None))
    db.commit()
    db.close()


def test_build_usa_candidato_explicitamente_sem_tocar_destino(tmp_path, monkeypatch):
    destino = tmp_path / "ativo.db"
    destino.write_bytes(b"ativo antigo")
    candidato = tmp_path / "candidato.db"
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "Guia teste.pdf").touch()
    md = tmp_path / "guia-teste.md"
    md.write_text("markdown", encoding="utf-8")
    monkeypatch.setattr(indexar, "converter_com_docling", lambda *_: [md])
    monkeypatch.setattr(indexar, "parse_markdown", lambda _: [
        (2, "DIAGNÓSTICO", "palavra " * 100, ["Dengue", "DIAGNÓSTICO"])])
    monkeypatch.setattr(indexar, "paginar", lambda *_: {})

    identidade = indexar.construir_candidato(docs, candidato)

    assert identidade.chunk_count == 1
    assert candidato.exists()
    assert destino.read_bytes() == b"ativo antigo"


def test_build_falho_remove_so_candidato(tmp_path, monkeypatch):
    destino = tmp_path / "ativo.db"
    destino.write_bytes(b"ativo antigo")
    candidato = tmp_path / "candidato.db"
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "Guia teste.pdf").touch()
    md = tmp_path / "guia-teste.md"
    md.write_text("markdown", encoding="utf-8")
    monkeypatch.setattr(indexar, "converter_com_docling", lambda *_: [md])
    monkeypatch.setattr(indexar, "parse_markdown", lambda _: [])
    monkeypatch.setattr(indexar, "paginar", lambda *_: {})

    with pytest.raises(ValueError):
        indexar.construir_candidato(docs, candidato)
    assert not candidato.exists()
    assert destino.read_bytes() == b"ativo antigo"


@pytest.mark.parametrize("sufixo", ["-wal", "-shm", "-journal"])
def test_publicacao_rejeita_sidecar(tmp_path, sufixo):
    candidato = tmp_path / "candidato.db"
    destino = tmp_path / "ativo.db"
    _candidato(candidato)
    destino.write_bytes(b"ativo antigo")
    Path(str(candidato) + sufixo).write_bytes(b"pendente")

    with pytest.raises(ValueError, match="sidecar"):
        indexar.publicar_candidato(candidato, destino)
    assert destino.read_bytes() == b"ativo antigo"
    assert candidato.exists()


def test_publicacao_faz_fsync_replace_unico_e_fsync_diretorio(tmp_path, monkeypatch):
    candidato = tmp_path / "candidato.db"
    destino = tmp_path / "ativo.db"
    _candidato(candidato)
    eventos = []
    fsync_real, replace_real = os.fsync, os.replace

    def fsync(fd):
        eventos.append("fsync")
        fsync_real(fd)

    def replace(origem, alvo):
        eventos.append("replace")
        replace_real(origem, alvo)

    monkeypatch.setattr(indexar.os, "fsync", fsync)
    monkeypatch.setattr(indexar.os, "replace", replace)
    identidade = indexar.publicar_candidato(candidato, destino)

    assert eventos == ["fsync", "replace", "fsync"]
    assert identidade.chunk_count == 1
    assert destino.exists() and not candidato.exists()


def test_publicacao_recusa_candidato_invalido_sem_alterar_destino(tmp_path):
    candidato = tmp_path / "candidato.db"
    candidato.write_bytes(b"nao sqlite")
    destino = tmp_path / "ativo.db"
    destino.write_bytes(b"ativo antigo")
    with pytest.raises(ValueError):
        indexar.publicar_candidato(candidato, destino)
    assert destino.read_bytes() == b"ativo antigo"


def test_lock_exclusivo_segundo_indexador_falha_sem_tocar_indice(tmp_path):
    destino = tmp_path / "ativo.db"
    destino.write_bytes(b"ativo antigo")
    with indexar.IndexBuildLock(destino):
        with pytest.raises(BlockingIOError):
            with indexar.IndexBuildLock(destino):
                pass
    assert destino.read_bytes() == b"ativo antigo"


def test_precomputacao_registra_identidade_real_de_embedding(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from epidemai.rag.recuperacao import retriever as retrieval

    candidato = tmp_path / "candidato.db"

    def construir(docs, path):
        _candidato(path)
        return True

    class RetrieverFalso:
        def __init__(self, cfg, carregar_modelo):
            self._emb_model = SimpleNamespace(_model_config=SimpleNamespace(_commit_hash="rev-real"))

        def carregar_embeddings(self):
            pass

        def fechar(self):
            pass

    monkeypatch.setattr(indexar, "_construir_indice", construir)
    monkeypatch.setattr(retrieval, "Retriever", RetrieverFalso)
    identidade = indexar.construir_candidato(tmp_path, candidato, precomputar_embeddings=True)
    assert identidade.embedding_model == indexar.settings.embedding_model
    assert identidade.embedding_revision == "rev-real"
    assert identidade.embed_max_length == indexar.settings.embed_max_length
    assert indexar.validar_candidato(candidato) == identidade
