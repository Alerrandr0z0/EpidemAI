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
