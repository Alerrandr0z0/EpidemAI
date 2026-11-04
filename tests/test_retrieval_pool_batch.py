from pathlib import Path
import pytest
from epidemai.config import Settings
from epidemai.retrieval import Retriever


def test_pool_resgata_bm25_apenas_depois_dos_filtros(retriever, monkeypatch):
    from dataclasses import replace
    from epidemai.retrieval import RetrievalTrace

    retriever.cfg = replace(retriever.cfg, top_k_pool=2, top_k_denso=5)
    monkeypatch.setattr(retriever, "buscar_denso", lambda q, k: [4, 5, 6])
    monkeypatch.setattr(retriever, "buscar_bm25", lambda q, k: [4, 5, 3, 6])
    monkeypatch.setattr(retriever, "rerank", lambda q, ids, k: ids[:k])
    trace = RetrievalTrace()
    retriever.buscar("teste", trace=trace)
    assert trace.filtrado == [4, 5, 6]
    assert trace.pool_rerank == [4, 5, 6]
    assert 3 not in trace.pool_rerank  # referência foi filtrada


def test_pool_sem_bm25_e_sem_corte(retriever, monkeypatch):
    from dataclasses import replace
    from epidemai.retrieval import RetrievalTrace

    monkeypatch.setattr(retriever, "buscar_denso", lambda q, k: [4, 5, 6])
    monkeypatch.setattr(retriever, "buscar_bm25", lambda q, k: [])
    retriever.cfg = replace(retriever.cfg, top_k_pool=2)
    trace = RetrievalTrace()
    retriever.buscar("teste", trace=trace)
    assert trace.pool_rerank == [4, 5]
    retriever.cfg = replace(retriever.cfg, top_k_pool=0)
    trace = RetrievalTrace()
    retriever.buscar("teste", trace=trace)
    assert trace.pool_rerank == [4, 5, 6]


def test_pontuar_repassa_rerank_batch(monkeypatch, retriever):
    from dataclasses import replace
    r = retriever
    r.cfg = replace(r.cfg, rerank_batch=16)

    monkeypatch.setattr(r, "db", type("MockDB", (), {"execute": lambda *a: [(1, "texto 1"), (2, "texto 2")]})())

    captured_batch = None
    class MockCE:
        def predict(self, pares, batch_size=8, show_progress_bar=False):
            nonlocal captured_batch
            captured_batch = batch_size
            return [0.5, 0.8]

    r._pontuar(MockCE(), "pergunta", [1, 2])
    assert captured_batch == 16


@pytest.mark.integration
def test_regressao_acuracia_21_casos_com_pool_20():
    import json
    from epidemai.pipeline import RagPipeline
    from epidemai.retrieval import RetrievalTrace

    cfg = Settings(index_db=Path("data/epidemai.db"), hippo_enabled=False)
    assert cfg.top_k_pool == 20
    assert cfg.rerank_batch == 20

    pipeline = RagPipeline(cfg, carregar_modelo=False)
    retriever = pipeline._retriever
    retriever.carregar_embeddings()
    retriever.warmup_reranker()

    todos = json.loads(Path("data/perguntas_dominio_v2.json").read_text())
    casos = [c for c in todos if not c.get("excluir")]
    assert len(casos) == 21

    acc3, acc5, ctx_acc = 0, 0, 0
    ouro_no_contexto: dict[str, set[int]] = {}
    for c in casos:
        trace = RetrievalTrace()
        hits = pipeline.recuperar(c["pergunta"], trace=trace)
        pipeline._empacotar(c["pergunta"], hits, trace=trace)
        gold = set(c["gabarito"])
        assert len(trace.pool_rerank) <= cfg.top_k_pool + cfg.top_k_denso
        if gold & set(h.chunk_id for h in hits[:3]):
            acc3 += 1
        if gold & set(h.chunk_id for h in hits[:5]):
            acc5 += 1
        ouro_no_contexto[c["pergunta"]] = gold & set(trace.contexto)
        if ouro_no_contexto[c["pergunta"]]:
            ctx_acc += 1

    assert acc3 >= 19
    assert acc5 >= 20
    # 21/21 no contexto com as 2 perguntas de vacinação reativadas e gabarito corrigido.
    assert ctx_acc == 21
    # Os dois casos que perdiam o ouro só no empacotamento: o 126 (coleta de
    # SRAG, pulado por tamanho) e o 1398 (definição de dengue, ~101 chars
    # acima da sobra antiga).
    assert 126 in ouro_no_contexto[
        "Quando o paciente com SRAG deve ser coletado para teste?"]
    assert 1398 in ouro_no_contexto[
        "Qual a definição de caso de dengue no Brasil?"]


@pytest.mark.integration
def test_pool_hibrido_preserva_casos_individuais_do_controle():
    import json
    from dataclasses import replace
    import pytest
    from epidemai.pipeline import RagPipeline

    cfg = Settings(index_db=Path("data/epidemai.db"), hippo_enabled=False,
                   rerank_engine="openvino")
    if not (cfg.openvino_model_dir / "openvino_model_int8.xml").is_file():
        pytest.skip("modelo OpenVINO INT8 indisponível")
    pipeline = RagPipeline(cfg, carregar_modelo=True)
    r = pipeline._retriever
    assert r is not None
    try:
        r.warmup_reranker()
        assert r.reranker_status()["engine"] == "openvino"
        casos = [c for c in json.loads(Path("data/perguntas_dominio_v2.json").read_text())
                 if not c.get("excluir")]
        assert len(casos) == 21
        for caso in casos:
            gold = set(caso["gabarito"])
            rankings = []
            for corte in (0, 20):
                r.cfg = replace(r.cfg, top_k_pool=corte)
                rankings.append([h.chunk_id for h in pipeline.recuperar(caso["pergunta"])])
            for k in (3, 5):
                if gold & set(rankings[0][:k]):
                    assert gold & set(rankings[1][:k]), (caso["pergunta"], k, rankings)
            if "definição de caso de dengue" in caso["pergunta"]:
                assert 1398 in rankings[1][:5]
        assert r.reranker_status()["engine"] == "openvino"
    finally:
        r.fechar()
