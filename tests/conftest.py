"""
FIXTURES DOS TESTES DE CARACTERIZAÇÃO
======================================

Estes testes não dizem o que o código **deveria** fazer. Dizem o que ele
**faz**, e cada afirmação aponta a medição que fixou aquele comportamento.

Por que caracterização e não especificação: o histórico do projeto é de três
otimizações que passaram porque "funcionava" (o teto por chunk do §54.7, o
empacotamento `break` do §53.4 e o `max_tokens` que o servidor ignora). As três
eram plausíveis na leitura e erradas na medição. Um teste que afirme a
intenção passa antes e depois da otimização; um teste que afirme o
comportamento medido quebra no dia em que alguém mexe.

O corpus aqui é sintético e minúsculo (7 linhas). Os números do corpus real
(2.192 chunks, 29 perguntas com gabarito) vivem em `data/sweep/*.json` e são
verificados pelos experimentos, não aqui — um teste de 2.192 linhas não roda
em 40 ms e não impede nenhum erro.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))


@pytest.fixture
def nlu_componentes_independentes(monkeypatch):
    """Opt-in: isola executor/API dos pesos, sem substituir parametrização."""
    from fakes_nlu import ServicoComponentesIndependentes
    from epidemai import composicao_nlu

    servico = ServicoComponentesIndependentes()
    monkeypatch.setattr(composicao_nlu, "obter_servico_nlu", lambda: servico)

# A suíte não escreve o log de metadados de produção (§62.25): `Settings` é
# criado no import logo abaixo, então o desligamento tem que vir antes. Quem
# quer exercitar o log usa `tmp_path` + `telemetria._registrar`, em
# tests/test_telemetria.py.
os.environ["EPIDEMAI_LOG_METADADOS"] = "off"

from epidemai.config import Settings  # noqa: E402
from epidemai.retrieval import Retriever, SearchHit  # noqa: E402

# Colunas da tabela `chunks` que o Retriever lê. O esquema real está em
# indexar.py:327; aqui basta o que o SELECT de `_corpus()` e `_eh_backmatter`
# pedem, mais `corpo`, que é a chave do dedup.
SCHEMA = """
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    guide TEXT, capitulo TEXT, secao TEXT, titulo TEXT,
    contexto TEXT, corpo TEXT, texto TEXT, janela INTEGER,
    pagina INTEGER
);
"""

# (id, titulo, corpo). Repete o corpo de 1 em 2 para exercitar o dedup, e
# dá a 3 e 7 um título de backmatter para exercitar o filtro.
CORPO_DENGUE = "A dengue é causada pelo mosquito Aedes aegypti e pelo "
CORPO_LEPTO = "A leptospirose tem como agente etiológico a Leptospira "
CORPO_GRAFICO = "Gráfico 1: casos de SRAG por semana epidemiológica."

LINHAS = [
    (1, "AGENTE ETIOLÓGICO", CORPO_DENGUE, "Leptospirose"),
    (2, "AGENTE ETIOLÓGICO", CORPO_DENGUE, "Leptospirose"),   # gêmeo do 1
    (3, "REFERÊNCIAS", CORPO_LEPTO, "Leptospirose"),          # backmatter
    (4, "SINAIS CLÍNICOS", "Febre, mialgia e cefaleia empacotados.", "Dengue"),
    (5, "DIAGNÓSTICO", CORPO_GRAFICO, "SRAG"),
    (6, "TRATAMENTO", "Hidratação oral e monitorização do paciente.", "Dengue"),
    (7, "SUMÁRIO", CORPO_GRAFICO, "SRAG"),                   # gêmeo do 5
]


GUIA_FIXO = "Guia de vigilância em saúde"


def _texto(linha) -> str:
    """Reproduz o que `indexar.py` grava em `texto`: cabeçalho canônico + corpo."""
    _id, titulo, corpo, capitulo = linha
    ctx = f"[Contexto Clínico: Guia: {GUIA_FIXO} | Agravo: {capitulo} | Seção: {titulo}]"
    return f"{ctx}\n\n{corpo}"


@pytest.fixture
def db(tmp_path) -> Path:
    """SQLite mínimo com o esquema que o Retriever toca."""
    import sqlite3

    caminho = tmp_path / "mini.db"
    con = sqlite3.connect(caminho)
    con.execute(SCHEMA)
    con.executemany(
        "INSERT INTO chunks (id, guide, capitulo, secao, titulo, contexto,"
        " corpo, texto, janela, pagina) VALUES (?,?,?,?,?,?,?,?,?,?)",
        [
            (_id, "GUIA", capitulo, titulo, titulo, capitulo, corpo,
             _texto(linha), 0, None)
            for linha in LINHAS
            for (_id, titulo, corpo, capitulo) in [linha]
        ],
    )
    from epidemai.index_contract import IndexIdentity, calcular_corpus_hash, gravar_identidade

    rows = list(con.execute("SELECT id, texto FROM chunks ORDER BY id"))
    gravar_identidade(con, IndexIdentity(
        1, 1, "2026-11-02T00:00:00Z", calcular_corpus_hash(rows), len(rows),
        None, None, None,
    ))
    con.commit()
    con.close()
    return caminho


@pytest.fixture
def cfg(db, tmp_path) -> Settings:
    """Settings apontando para o mini-corpus e um cache_dir descartável.

    `Settings` é um dataclass **frozen** e não tem `model_copy` (armadilha já
    paga nos experimentos): a forma de derivar uma variante é
    `dataclasses.replace`.

    `rerank_enabled=False` por omissão: com o reranker ligado o cross-encoder
    de verdade entra no caminho e o teste deixa de ser unitário. (É também a
    armadilha do harness que já custou uma medição: `buscar()` com rerank
    ligado devolve o pool reranqueado, não a união do RRF.)
    """
    return dataclasses.replace(
        Settings(),
        index_db=db,
        cache_dir=tmp_path / "cache",
        rerank_enabled=False,
    )


@pytest.fixture
def retriever(cfg) -> Retriever:
    """Retriever SEM modelo de embedding, de verdade.

    `carregar_modelo=False` não basta: `__init__` respeita a flag, mas o
    primeiro `buscar()` chama `buscar_denso` -> `_scores_brutos` ->
    `_vetor_query` -> `carregar_embeddings()`, e o modelo de 2 GB entra.
    Foi o que aconteceu na primeira versão desta suíte: 64 testes unitários
    levando 13 s cada rodada, com `torch` aberto e o cache do HF no meio.

    Aqui `_V` e `_ids` são preenchidos com uma matriz identidade e o encode da
    pergunta vira um vetor determinístico derivado de hash. O lado lexical
    (bm25s) continua sendo o real — ele é rápido e não tem modelo.
    """
    r = Retriever(cfg, carregar_modelo=False)
    n = len(LINHAS)
    r._V = np.eye(n, dtype=np.float32)
    r._ids = [linha[0] for linha in LINHAS]
    r._vetor_query = _vetor_deterministico
    return r


def _vetor_deterministico(pergunta: str) -> np.ndarray:
    """'Embedding' da pergunta: Stable hash -> sinal, normalizado.

    Usa `hashlib` e não `hash()` porque o hash de string do Python é salgado
    por processo: o mesmo teste daria ranking diferente em duas execuções.
    """
    n = len(LINHAS)
    v = np.zeros(n, dtype=np.float32)
    for i in range(n):
        dig = hashlib.sha256(f"{pergunta}|{i}".encode()).digest()
        v[i] = (dig[0] / 255.0) - 0.5
    return v / np.linalg.norm(v)


def hit(chunk_id: int = 1, score: float = 1.0, corpo: str = "texto",
        titulo: str = "T", guia: str = "G", capitulo: str = "C",
        pagina: int | None = None) -> SearchHit:
    """Atalho para um SearchHit isolado, sem passar pelo banco."""
    return SearchHit(chunk_id=chunk_id, score=score, titulo=titulo,
                     contexto=capitulo, corpo=corpo, guia=guia,
                     capitulo=capitulo, secao=titulo, pagina=pagina)
