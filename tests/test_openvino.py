from pathlib import Path
import numpy as np
import pytest
from epidemai.openvino_reranker import OpenVinoReranker


@pytest.mark.parametrize("caminho", ["warmup", "rerank"])
@pytest.mark.parametrize("modulo", ["openvino", "outra_dependencia"])
def test_fallback_modulo_ausente(retriever, monkeypatch, caminho, modulo):
    from dataclasses import replace

    retriever.cfg = replace(retriever.cfg, rerank_enabled=True, rerank_engine="openvino")

    class FalhaOpenVino:
        def predict(self, *args, **kwargs):
            raise ModuleNotFoundError(f"No module named {modulo}", name=modulo)

    chamadas = []

    class CrossEncoder:
        def predict(self, pares, **kwargs):
            chamadas.append(pares)
            return np.array([1.0] * len(pares))

    monkeypatch.setattr(retriever, "_openvino", lambda: FalhaOpenVino())
    monkeypatch.setattr(retriever, "_ce", lambda *args: CrossEncoder())

    def executar():
        if caminho == "warmup":
            retriever.warmup_reranker()
        else:
            assert retriever.rerank("pergunta", [4], 1) == [4]

    if modulo != "openvino":
        with pytest.raises(ModuleNotFoundError, match=modulo):
            executar()
        assert retriever.reranker_status()["engine"] == "openvino"
    else:
        executar()
        assert chamadas
        assert retriever.reranker_status()["engine"] == "cross-encoder"


def test_status_antes_de_carregar(tmp_path):
    reranker = OpenVinoReranker(tmp_path / "modelo")
    st = reranker.status()
    assert st["engine"] == "openvino"
    assert st["loaded"] is False
    assert st["precision"] == "int8"


def test_carregar_caminho_inexistente_lanca_filenotfound(tmp_path):
    reranker = OpenVinoReranker(tmp_path / "inexistente")
    with pytest.raises(FileNotFoundError, match="modelo OpenVINO não encontrado"):
        reranker.carregar()


def test_predict_loteia_e_retorna_array_1d(monkeypatch, tmp_path):
    modelo_dir = tmp_path / "modelo"
    modelo_dir.mkdir()
    (modelo_dir / "openvino_model_int8.xml").touch()

    class MockCompiledModel:
        def __call__(self, inputs):
            batch_len = len(inputs["input_ids"])
            return [np.array([[float(i + 1)] for i in range(batch_len)], dtype=np.float32)]

    class MockCore:
        def set_property(self, device, props): pass
        def read_model(self, xml_path): return object()
        def compile_model(self, model, device): return MockCompiledModel()

    class MockTokenizer:
        def __call__(self, queries, docs, padding=True, truncation=True, max_length=512, return_tensors="np"):
            return {
                "input_ids": np.zeros((len(queries), 10), dtype=np.int64),
                "attention_mask": np.ones((len(queries), 10), dtype=np.int64),
            }

    import openvino
    from transformers import AutoTokenizer

    monkeypatch.setattr(openvino, "Core", MockCore)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: MockTokenizer())

    reranker = OpenVinoReranker(modelo_dir, threads=4, batch_size=2)
    pares = [("p", "d1"), ("p", "d2"), ("p", "d3")]
    scores = reranker.predict(pares, batch_size=2)

    assert isinstance(scores, np.ndarray)
    assert scores.ndim == 1
    assert len(scores) == 3
    assert reranker.status()["loaded"] is True


def test_retriever_despacha_para_openvino(monkeypatch):
    from epidemai.config import Settings
    from epidemai.retrieval import Retriever

    cfg = Settings(
        rerank_enabled=True,
        rerank_engine="openvino",
        index_db=Path("data/epidemai.db"),
    )
    r = Retriever(cfg, carregar_modelo=False)

    chamadas = []
    class MockOV:
        def predict(self, pares, batch_size=20, show_progress_bar=False):
            chamadas.append(pares)
            return np.array([0.9, 0.1], dtype=np.float32)
        def status(self):
            return {"engine": "openvino", "loaded": True, "precision": "int8"}

    mock_ov = MockOV()
    r._openvino_model = mock_ov
    monkeypatch.setattr(r, "_openvino", lambda: mock_ov)
    monkeypatch.setattr(r, "db", type("MockDB", (), {"execute": lambda *a: [(10, "doc 10"), (20, "doc 20")]})())

    ordem = r.rerank("pergunta teste", [10, 20], 2)
    assert ordem == [10, 20]
    assert len(chamadas) == 1
    assert r.reranker_status()["engine"] == "openvino"
    assert r.reranker_status()["loaded"] is True


def test_retriever_openvino_fallback_consolida_cross_encoder(monkeypatch):
    from epidemai.config import Settings
    from epidemai.retrieval import Retriever

    cfg = Settings(
        rerank_enabled=True,
        rerank_engine="openvino",
        openvino_model_dir=Path("/caminho/inexistente"),
        index_db=Path("data/epidemai.db"),
    )
    r = Retriever(cfg, carregar_modelo=False)
    monkeypatch.setattr(r, "db", type("MockDB", (), {"execute": lambda *a: [(10, "doc 10")]})())
    monkeypatch.setattr(r, "_pontuar", lambda ce, p, c: np.array([1.0], dtype=np.float32))

    ordem = r.rerank("pergunta", [10], 1)
    assert ordem == [10]
    assert r.cfg.rerank_engine == "cross-encoder"
    assert r.reranker_status()["engine"] == "cross-encoder"


def test_openvino_inputs_filtra_portas_do_modelo(monkeypatch, tmp_path):
    modelo_dir = tmp_path / "modelo"
    modelo_dir.mkdir()
    (modelo_dir / "openvino_model_int8.xml").touch()

    class MockInput:
        def __init__(self, name): self.any_name = name

    captured_inputs = {}
    class MockCompiledModel:
        inputs = [MockInput("input_ids"), MockInput("attention_mask")]
        def __call__(self, inputs):
            captured_inputs.update(inputs)
            return [np.array([[1.0]], dtype=np.float32)]

    class MockCore:
        def set_property(self, device, props): pass
        def read_model(self, xml_path): return object()
        def compile_model(self, model, device): return MockCompiledModel()

    class MockTokenizer:
        def __call__(self, queries, docs, **kwargs):
            return {
                "input_ids": np.zeros((1, 5), dtype=np.int64),
                "attention_mask": np.ones((1, 5), dtype=np.int64),
                "token_type_ids": np.zeros((1, 5), dtype=np.int64),
                "unsupported_key": np.zeros((1, 5), dtype=np.int64),
            }

    import openvino
    from transformers import AutoTokenizer

    monkeypatch.setattr(openvino, "Core", MockCore)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: MockTokenizer())

    reranker = OpenVinoReranker(modelo_dir, threads=1, batch_size=1)
    reranker.predict([("q", "d")])

    assert "unsupported_key" not in captured_inputs
    assert "token_type_ids" not in captured_inputs
    assert "input_ids" in captured_inputs
    assert "attention_mask" in captured_inputs



def test_gerar_pares_calibracao_exclui_gabarito(tmp_path):
    import json
    import sqlite3
    from epidemai.openvino_export import gerar_pares_calibracao

    db_path = tmp_path / "test.db"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, capitulo TEXT, secao TEXT, texto TEXT)")
    for i in range(1, 10):
        con.execute("INSERT INTO chunks VALUES (?, ?, ?, ?)", (i, "Cap", "Sec", f"Texto detalhado do chunk {i} com mais de cem caracteres para calibracao " * 2))
    con.commit()
    con.close()

    gabarito_path = tmp_path / "gabarito.json"
    gabarito_path.write_text(json.dumps([{"pergunta": "p", "gabarito": [1, 2, 3]}]))

    pares = gerar_pares_calibracao(db_path, gabarito_path, num_amostras=5)
    assert len(pares) == 5
    for p, texto in pares:
        assert "chunk 1 " not in texto
        assert "chunk 2 " not in texto
        assert "chunk 3 " not in texto


def test_validacao_end_to_end_openvino_retencao_acuracia():
    import json
    from epidemai.config import Settings
    from epidemai.pipeline import RagPipeline
    from epidemai.retrieval import RetrievalTrace

    model_dir = Path("data/models/unicamp-dl--mMiniLM-L6-v2-pt-v2-openvino-int8")
    if not (model_dir / "openvino_model_int8.xml").is_file() and not (model_dir / "openvino_model.xml").is_file():
        pytest.skip("modelo OpenVINO ainda não exportado")

    cfg = Settings(index_db=Path("data/epidemai.db"), hippo_enabled=False, rerank_engine="openvino")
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
        if gold & {h.chunk_id for h in hits[:3]}:
            acc3 += 1
        if gold & {h.chunk_id for h in hits[:5]}:
            acc5 += 1
        if gold & set(trace.contexto):
            ctx_acc += 1

    assert acc3 >= 17
    assert acc5 >= 18
    assert ctx_acc >= 16


