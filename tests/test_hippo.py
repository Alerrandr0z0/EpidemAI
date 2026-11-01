import numpy as np
from scipy.sparse import csr_matrix
from epidemai.hippo import (
    construir_grafo,
    difundir_pagerank,
    sementes_da_pergunta,
    boost_chunks,
    carregar_lexico,
)

CORPUS = [
    (1, "SRAG grave exige Oseltamivir em idoso"),
    (2, "Dengue causa Fadiga"),
    (3, "Vacinação anual reduz complicações de SRAG"),
]   # chunk 1: {srag, oseltamivir, idoso}; 2: {dengue, fadiga}; 3: {vacinacao, srag}


def test_coocorrencia_cria_aresta_e_normaliza():
    W, ents, chunk_ent = construir_grafo(CORPUS, carregar_lexico())
    srag, osel = ents["srag"], ents["oseltamivir"]
    assert W[osel, srag] > 0 and W[srag, ents["vacinacao"]] > 0
    assert W[osel, ents["dengue"]] == 0             # nunca coocorrem no CORPUS


def test_pagerank_difunde_para_vizinhos():
    W, ents, chunk_ent = construir_grafo(CORPUS, carregar_lexico())
    p = difundir_pagerank({ents["srag"]: 1.0}, W)
    assert 0.999 < p.sum() <= 1.001                  # conservação de massa com W col-estocástica
    assert p[ents["oseltamivir"]] > p[ents["dengue"]] # multi-hop: srag→oseltamivir (dengue em componente própria: 0)


def test_boost_prioriza_chunk_reativo():
    W, ents, chunk_ent = construir_grafo(CORPUS, carregar_lexico())
    p = difundir_pagerank({ents["srag"]: 1.0}, W)
    b = boost_chunks(p, chunk_ent)
    assert b[1] > b[2] >= 0


def test_sementes_da_pergunta_ativa_so_lexico():
    ents = {"dengue": 0, "srag": 3, "oseltamivir": 4, "idoso": 5}
    sem = sementes_da_pergunta("conduta para SRAG em idoso diabético", ents, carregar_lexico())
    assert set(sem) == {"srag", "idoso"}             # 'diabetico' está no léxico, não é nó -> descartado


def test_flag_default_desligada():
    from epidemai.config import Settings
    s = Settings()
    assert s.hippo_enabled is False and s.hippo_alpha == 0.5   # Review Focus 5


def test_retriever_hippo_aplica_boost_em_busca(monkeypatch):
    import sqlite3
    from types import SimpleNamespace
    from epidemai.retrieval import Retriever

    r = Retriever.__new__(Retriever)
    r.cfg = SimpleNamespace(
        top_k_final=2, top_k_denso=2, expansao_consultas=False,
        fusao="rrf", rrf_k=60, top_k_pool=0,
        pool_sem_backmatter=False, pool_dedup=False,
        rerank_enabled=False, hippo_enabled=True, hippo_alpha=1.0,
    )
    r.buscar_bm25 = lambda p, k: [1, 2]
    r.buscar_denso = lambda p, k: [1, 2]
    r._eh_backmatter = lambda cid: False
    r._sem_duplicatas = lambda ordem: ordem

    # Hippo bundle: W com 1 nó, chunk 2 tem entidade 0, chunk 1 não tem
    W = csr_matrix(np.array([[1.0]]))
    ents = {"srag": 0}
    chunk_ent = {1: [], 2: [0]}
    lex = {"agravo": ("srag",)}
    r._hippo_bundle = (W, ents, chunk_ent, lex)

    hits_score = {}
    orig_buscar = r.buscar
    # Vamos interceptar os cids retornados
    r.rerank = lambda p, candidatos, k: candidatos[:k]
    r.db = sqlite3.connect(":memory:")
    r.db.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, titulo TEXT, contexto TEXT, corpo TEXT, guide TEXT, capitulo TEXT, secao TEXT, pagina INTEGER)")
    r.db.executemany("INSERT INTO chunks VALUES (?, 'T', 'C', 'B', 'G', 'CP', 'S', 1)", [(1,), (2,)])

    hits = r.buscar("paciente com SRAG")
    # Sem boost, chunk 1 e 2 teriam scores iguais (pos 1 e 2 em ambas as listas -> score(1) > score(2)).
    # Com boost do hippo, chunk 2 recebe boost (tem SRAG) e ultrapassa chunk 1!
    assert [h.chunk_id for h in hits] == [2, 1]

