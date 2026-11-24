import numpy as np
import pytest
from dataclasses import replace
from scipy.sparse import csr_matrix
from epidemai.rag.recuperacao.hippo import (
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
    assert s.hippo_enabled is False and s.hippo_top_k == 5


def test_ranking_exclui_zero_existentes_e_desempata_por_id():
    from epidemai.rag.recuperacao.hippo import ranquear_chunks

    ranking = ranquear_chunks(np.array([0.5, 0.0]),
                               {4: [0], 2: [0], 3: [1], 1: [0], 5: []},
                               excluir={1}, top_k=2)
    assert ranking == [(2, 0.5), (4, 0.5)]


def test_hippo_adiciona_chunk_novo_ao_reranker_sem_reforcar_presentes(retriever):
    from epidemai.retrieval import RetrievalTrace

    retriever.cfg = replace(retriever.cfg, hippo_enabled=True, hippo_top_k=2,
                            top_k_final=5, top_k_denso=2, pool_dedup=False,
                            pool_sem_backmatter=False, expansao_consultas=False)
    retriever.buscar_bm25 = lambda p, k: [1, 2]
    retriever.buscar_denso = lambda p, k: [1, 2]
    retriever._hippo_bundle = (csr_matrix(np.array([[1.0]])), {"srag": 0},
                                {1: [0], 2: [0], 4: [0]}, {"agravo": ("srag",)})
    pools = []
    retriever.rerank = lambda p, candidatos, k: (pools.append(list(candidatos)) or candidatos[:k])
    trace = RetrievalTrace()

    hits = retriever.buscar("paciente com SRAG", trace=trace)

    assert pools == [[1, 2, 4]]
    assert trace.hippo == [4]
    assert hits[0].score == pytest.approx(2 / 61)
    assert hits[0].origens == ["bm25", "denso"]
    assert hits[2].origens == ["hippo"]
    assert hits[2].score == pytest.approx(1 / 61)


def test_sem_sementes_nao_adiciona_candidatos(retriever, monkeypatch):
    import epidemai.rag.recuperacao.hippo as hippo
    from epidemai.retrieval import RetrievalTrace

    retriever.cfg = replace(retriever.cfg, hippo_enabled=True, expansao_consultas=False)
    retriever._hippo_bundle = (csr_matrix(np.array([[1.0]])), {"srag": 0},
                                {4: [0]}, {"agravo": ("srag",)})
    monkeypatch.setattr(hippo, "difundir_pagerank", lambda *_: pytest.fail("sem sementes"))
    trace = RetrievalTrace()
    retriever.buscar("pergunta sem entidade", trace=trace)
    assert trace.hippo == []


def test_grafo_usa_corpo_sem_contaminacao_do_cabecalho(retriever, db):
    import sqlite3

    con = sqlite3.connect(db)
    con.execute("UPDATE chunks SET titulo='COVID-19 influenza', "
                "texto='COVID-19 influenza' WHERE id=1")
    con.commit()
    con.close()
    _, entidades, _, _ = retriever._hippo()
    assert "covid-19" not in entidades
    assert "influenza" not in entidades


def test_hippo_exige_fusao_rrf():
    from epidemai.config import Settings
    with pytest.raises(ValueError, match="Hippo exige"):
        Settings(hippo_enabled=True, fusao="dense")


def test_variavel_alpha_obsoleta_emite_aviso(monkeypatch):
    from epidemai.config import Settings
    monkeypatch.setenv("EPIDEMAI_HIPPO_ALPHA", "0.8")
    with pytest.warns(DeprecationWarning, match="HIPPO_ALPHA"):
        Settings()
