from pathlib import Path
import numpy as np
import pytest
from epidemai.rag.recuperacao.openvino_reranker import OpenVinoReranker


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
    assert st["precision"] == "unknown"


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


def test_openvino_reranker_aceita_latency_hint_e_cache_dir(tmp_path):
    modelo_dir = tmp_path / "modelo"
    cache = tmp_path / "ov_cache"
    reranker = OpenVinoReranker(modelo_dir, latency_hint=True, cache_dir=cache)
    st = reranker.status()
    assert st["latency_hint"] is True
    assert st["cache_dir"] == str(cache)


def test_openvino_predict_ordenado_preserva_ordem_original(monkeypatch, tmp_path):
    modelo_dir = tmp_path / "modelo"
    modelo_dir.mkdir()
    (modelo_dir / "openvino_model_int8.xml").touch()

    # Cada par recebe um score determinístico baseado no doc text
    class MockCompiledModel:
        def __call__(self, inputs):
            scores = []
            for row in inputs["input_ids"]:
                scores.append([float(row[0]) * 10.0])
            return [np.array(scores, dtype=np.float32)]

    class MockCore:
        def set_property(self, *args, **kwargs): pass
        def read_model(self, xml_path): return object()
        def compile_model(self, model, device): return MockCompiledModel()

    class MockTokenizer:
        def __call__(self, queries, docs, padding=True, truncation=True, max_length=512, return_tensors="np"):
            ids = []
            for doc in docs:
                val = int(doc.split("_")[0].replace("d", ""))
                ids.append([val] + [0] * 9)
            return {
                "input_ids": np.array(ids, dtype=np.int64),
                "attention_mask": np.ones((len(queries), 10), dtype=np.int64),
            }

    import openvino
    from transformers import AutoTokenizer

    monkeypatch.setattr(openvino, "Core", MockCore)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: MockTokenizer())

    reranker = OpenVinoReranker(modelo_dir, batch_size=2)
    # Pares com comprimentos variados de forma inversa à ordem
    pares = [("p", "d1_comprimento_muito_longo"), ("p", "d2_curto"), ("p", "d3_medio")]
    
    # Com ordenação por comprimento ativada
    scores = reranker.predict(pares, ordenar_por_comprimento=True)
    assert len(scores) == 3
    # A ordem dos scores deve bater com os pares originais [d1, d2, d3]
    assert scores[0] == 10.0
    assert scores[1] == 20.0
    assert scores[2] == 30.0



def test_retriever_despacha_para_openvino(monkeypatch, retriever):
    from dataclasses import replace

    cfg = replace(retriever.cfg,
        rerank_enabled=True,
        rerank_engine="openvino",
    )
    r = retriever
    r.cfg = cfg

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


def test_retriever_openvino_fallback_consolida_cross_encoder(monkeypatch, retriever):
    from dataclasses import replace

    cfg = replace(retriever.cfg,
        rerank_enabled=True,
        rerank_engine="openvino",
        openvino_model_dir=Path("/caminho/inexistente"),
    )
    r = retriever
    r.cfg = cfg
    monkeypatch.setattr(r, "db", type("MockDB", (), {"execute": lambda *a: [(10, "doc 10")]})())
    monkeypatch.setattr(r, "_ce", lambda *args: object())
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



def test_calibracao_sem_gabarito_falha_fechado(tmp_path):
    from epidemai.rag.recuperacao.openvino_export import gerar_pares_calibracao
    with pytest.raises(FileNotFoundError):
        gerar_pares_calibracao(tmp_path / "banco.db", tmp_path / "ausente.json")


def test_exportacao_recusa_diretorio_nao_vazio(tmp_path):
    from epidemai.rag.recuperacao.openvino_export import exportar_openvino_int8
    destino = tmp_path / "modelo"
    destino.mkdir()
    (destino / "openvino_model_int8.xml").write_text("modelo anterior")
    with pytest.raises(FileExistsError):
        exportar_openvino_int8(tmp_path / "banco.db", tmp_path / "gabarito.json", destino)
    assert (destino / "openvino_model_int8.xml").read_text() == "modelo anterior"


def test_metadados_registram_hashes_e_versoes_dos_artefatos(tmp_path):
    import hashlib
    from epidemai.rag.recuperacao.openvino_export import metadados_exportacao
    import sqlite3
    banco = tmp_path / "corpus.db"
    gabarito = tmp_path / "ouro.json"
    modelo = tmp_path / "modelo"
    modelo.mkdir()
    with sqlite3.connect(banco) as con:
        con.execute("CREATE TABLE chunks (id INTEGER, texto TEXT)")
        con.execute("INSERT INTO chunks VALUES (1, 'corpus')")
    gabarito.write_bytes(b"gabarito")
    (modelo / "openvino_model_int8.xml").write_bytes(b"xml")
    (modelo / "openvino_model_int8.bin").write_bytes(b"pesos")
    (modelo / "tokenizer.json").write_bytes(b"tokenizador")
    meta = metadados_exportacao(banco, gabarito, modelo, "org/modelo", "abc123", 3)
    digest = lambda b: hashlib.sha256(b).hexdigest()
    assert len(meta["corpus_sha256"]) == 64
    assert meta["corpus_snapshot"] == "sqlite-backup"
    assert meta["gabarito_sha256"] == digest(b"gabarito")
    assert meta["artefatos_sha256"]["openvino_model_int8.bin"] == digest(b"pesos")
    assert meta["artefatos_sha256"]["tokenizer.json"] == digest(b"tokenizador")
    assert meta["model_revision"] == "abc123"
    assert meta["calibration_samples"] == 3
    assert {"nncf", "openvino", "optimum-intel", "transformers"} <= meta["dependencies"].keys()


def test_metadados_hash_inclui_dados_ainda_no_wal(tmp_path):
    import sqlite3
    from epidemai.rag.recuperacao.openvino_export import metadados_exportacao
    banco = tmp_path / "corpus.db"
    gabarito = tmp_path / "ouro.json"
    modelo = tmp_path / "modelo"
    modelo.mkdir()
    gabarito.write_bytes(b"{}")
    con = sqlite3.connect(banco)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE chunks (id INTEGER, texto TEXT)")
    con.execute("INSERT INTO chunks VALUES (1, 'primeiro')")
    con.commit()
    antes = metadados_exportacao(banco, gabarito, modelo, "m", None, 0)
    con.execute("INSERT INTO chunks VALUES (2, 'segundo')")
    con.commit()
    depois = metadados_exportacao(banco, gabarito, modelo, "m", None, 0)
    con.close()
    assert antes["corpus_sha256"] != depois["corpus_sha256"]


def test_metadados_incluem_exclusoes_ouro_e_estatisticas_dos_pares(tmp_path):
    import json
    import sqlite3
    from epidemai.rag.recuperacao.openvino_export import metadados_exportacao

    banco = tmp_path / "corpus.db"
    with sqlite3.connect(banco) as con:
        con.execute("CREATE TABLE chunks (id INTEGER, texto TEXT)")
    gabarito = tmp_path / "ouro.json"
    gabarito.write_text(json.dumps([
        {"pergunta": "p1", "gabarito": [10, 2]},
        {"pergunta": "p2", "gabarito": [5, 2]},
    ]), encoding="utf-8")
    modelo = tmp_path / "modelo"
    modelo.mkdir()
    pares = [("p1", "abc" * 10), ("p2", "xyz" * 50)]
    meta = metadados_exportacao(banco, gabarito, modelo, "m", None, len(pares), pares=pares)
    assert meta["gold_exclusions"] == [2, 5, 10]
    assert meta["calibration_stats"] == {
        "min_chars": 30,
        "max_chars": 150,
        "median_chars": 90.0,
    }


def test_status_nao_afirma_int8_para_modelo_desconhecido(tmp_path):
    from epidemai.rag.recuperacao.openvino_reranker import OpenVinoReranker
    (tmp_path / "openvino_model.xml").write_text("<net/>")
    assert OpenVinoReranker(tmp_path).status()["precision"] != "int8"


def test_calibracao_preserva_texto_longo_ate_tokenizacao(tmp_path):
    import json
    import sqlite3
    from epidemai.rag.recuperacao.openvino_export import gerar_pares_calibracao
    banco = tmp_path / "dados.db"
    with sqlite3.connect(banco) as con:
        con.execute("CREATE TABLE chunks (id INTEGER, capitulo TEXT, secao TEXT, texto TEXT)")
        con.execute("INSERT INTO chunks VALUES (1, 'tema', 'seção', ?)", ("texto " * 300,))
    gabarito = tmp_path / "ouro.json"
    gabarito.write_text(json.dumps([{"gabarito": [2]}]))
    pares = gerar_pares_calibracao(banco, gabarito, 1)
    assert len(pares[0][1]) == 1800


def test_gerar_pares_calibracao_exclui_gabarito(tmp_path):
    import json
    import sqlite3
    from epidemai.rag.recuperacao.openvino_export import gerar_pares_calibracao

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


@pytest.mark.integration
def test_validacao_end_to_end_openvino_retencao_acuracia():
    import json
    from epidemai.core.config import Settings
    from epidemai.rag.pipeline import RagPipeline
    from epidemai.rag.recuperacao.retriever import RetrievalTrace

    model_dir = Path("data/models/unicamp-dl--mMiniLM-L6-v2-pt-v2-openvino-int8")
    if not (model_dir / "openvino_model_int8.xml").is_file() and not (model_dir / "openvino_model.xml").is_file():
        pytest.skip("modelo OpenVINO ainda não exportado")

    cfg = Settings(index_db=Path("data/epidemai.db"), rerank_engine="openvino")
    pipeline = RagPipeline(cfg, carregar_modelo=False)
    retriever = pipeline._retriever
    retriever.carregar_embeddings()
    retriever.warmup_reranker()

    todos = json.loads(Path("data/perguntas_dominio_v2.json").read_text())
    casos = [c for c in todos if not c.get("excluir")]
    assert len(casos) == 21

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

    assert acc3 >= 19
    assert acc5 >= 20
    assert ctx_acc >= 20
