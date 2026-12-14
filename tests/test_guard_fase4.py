"""Testes da Fase 4: CitationGuard (numerais por extenso e CID-10) e ordenação de vizinhos."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

from epidemai.rag.geracao.guard import CitationGuard
from epidemai.rag.recuperacao.retriever import Retriever


def test_guard_numeral_extenso_lastreado_por_digito():
    guard = CitationGuard("O tratamento dura 5 dias.")
    verdict = guard.verificar("Administrar por cinco dias.")
    assert verdict.aprovado is True
    assert verdict.numeros_sem_lastro == []


def test_guard_numeral_extenso_sem_lastro_reprovado():
    guard = CitationGuard("O tratamento dura 5 dias.")
    verdict = guard.verificar("Administrar por sete dias.")
    assert verdict.aprovado is False
    assert "sete" in verdict.numeros_sem_lastro


def test_guard_nao_flagra_artigo_um_ou_uma():
    guard = CitationGuard("Conduta clínica recomendada.")
    verdict = guard.verificar("Adotar uma conduta clínica e um acompanhamento.")
    assert verdict.aprovado is True


def test_guard_cid10_lastreado_e_nao_lastreado():
    guard = CitationGuard("Dengue (CID-10: A90) e COVID-19 (U07.1).")
    assert guard.verificar("Caso compatível com A90 e U07.1.").aprovado is True
    reprovado = guard.verificar("Caso compatível com A91.")
    assert reprovado.aprovado is False
    assert "A91" in reprovado.numeros_sem_lastro


def test_expandir_vizinhos_ordena_por_ce_scores():
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE chunks (id INT PRIMARY KEY, guide TEXT, capitulo TEXT, titulo TEXT, janela INT)"
    )
    db.executemany(
        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
        [
            (1, "guia1", "Cap 1", "Sec A", 0),
            (2, "guia1", "Cap 1", "Sec A", 0),
            (3, "guia1", "Cap 2", "Sec B", 0),
        ],
    )
    retriever = Retriever.__new__(Retriever)
    retriever.db = db
    retriever.cfg = SimpleNamespace(expandir_vizinhos=True, vizinho_janela=1, vizinhos_pais=1)
    retriever._emb_model = object()
    ce_scores = {1: 5.0, 3: 1.0}
    ordenados = retriever._expandir_vizinhos_adjacentes(
        [1, 3],
        ce_scores=ce_scores,
        denso_top=[],
    )
    assert ordenados == [1, 2, 3]
    assert ce_scores[2] == 4.85
