from pathlib import Path
from epidemai.config import Settings
from epidemai.retrieval import Retriever


def test_pontuar_repassa_rerank_batch(monkeypatch):
    cfg = Settings(rerank_batch=16, index_db=Path("data/epidemai.db"))
    r = Retriever(cfg, carregar_modelo=False)

    monkeypatch.setattr(r, "db", type("MockDB", (), {"execute": lambda *a: [(1, "texto 1"), (2, "texto 2")]})())

    captured_batch = None
    class MockCE:
        def predict(self, pares, batch_size=8, show_progress_bar=False):
            nonlocal captured_batch
            captured_batch = batch_size
            return [0.5, 0.8]

    r._pontuar(MockCE(), "pergunta", [1, 2])
    assert captured_batch == 16


def test_regressao_acuracia_19_casos_com_pool_20():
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
    assert len(casos) == 19

    acc3, acc5, ctx_acc = 0, 0, 0
    for c in casos:
        trace = RetrievalTrace()
        hits = pipeline.recuperar(c["pergunta"], trace=trace)
        pipeline._empacotar(c["pergunta"], hits, trace=trace)
        gold = set(c["gabarito"])
        assert len(trace.pool_rerank) <= 20
        if gold & set(h.chunk_id for h in hits[:3]):
            acc3 += 1
        if gold & set(h.chunk_id for h in hits[:5]):
            acc5 += 1
        if gold & set(trace.contexto):
            ctx_acc += 1

    assert acc3 >= 17
    assert acc5 >= 18
    assert ctx_acc >= 16

