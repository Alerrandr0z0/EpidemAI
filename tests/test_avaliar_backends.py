from types import SimpleNamespace
import copy
import pytest

from experiments import avaliar_backends_worker as worker


def test_worker_mede_contexto_distinto_do_hit(monkeypatch, tmp_path):
    caso = SimpleNamespace(pergunta="pergunta", gabarito=[10])
    chamadas = []
    class Retriever:
        index_identity = None
        def _ce(self, *args): raise AssertionError("unexpected fallback")
        def carregar_embeddings(self): pass
        def warmup_reranker(self): self._ce(worker.Settings().cross_encoder_model, False, 512)
        def fechar(self): pass
    class Pipeline:
        def __init__(self, *args, **kwargs): self._retriever = Retriever()
        def recuperar(self, pergunta, trace):
            chamadas.append(pergunta)
            self._retriever._ce(worker.Settings().cross_encoder_model, False, 512)
            return [SimpleNamespace(chunk_id=10)]
        def _empacotar(self, pergunta, hits, trace): trace.contexto = [20]
    monkeypatch.setattr(worker, "RagPipeline", Pipeline)
    monkeypatch.setattr(worker, "carregar_casos", lambda p: [caso])
    monkeypatch.setattr(worker, "aplicar_assinaturas_baseline", lambda *a: None)
    monkeypatch.setattr(worker, "validar_gabarito_por_conteudo", lambda *a: {})
    monkeypatch.setattr(worker, "criar", lambda *a: object())
    result = worker.executar(tmp_path, tmp_path, tmp_path, "onnx-fp32", tmp_path, tmp_path)
    assert chamadas[0] != "pergunta" and chamadas[-1] == "pergunta"
    assert result["perguntas"][0]["recuperados"] == [10]
    assert result["perguntas"][0]["contexto"] == [20]
    assert result["perguntas"][0]["contexto_sucesso"] is False
    assert set(result["rss_kib"]) >= {"aquecido", "pos_workload", "pico"}
    assert set(result["latencia_ms"]) >= {"p50", "p95"}
    assert "model_revision" in result
    assert "model_artifact_hashes" in result


def _run():
    return {"complete": True, "indice": {"hash": "x"}, "configuracao": {"model": "x"},
        "cpu_affinity": [0, 2], "batch_size": 8, "gabarito_sha256": "abc",
        "latencia_ms": {"p50": 100, "p95": 200}, "rss_kib": {"aquecido": 1000},
        "perguntas": [{"pergunta": "a", "gabarito": [1], "recuperados": [1], "contexto": [1]},
                      {"pergunta": "b", "gabarito": [2], "recuperados": [3], "contexto": []}]}


def test_gate_aceita_iguais_e_registra_contexto():
    from experiments.avaliar_backends import comparar
    a = _run()
    b = copy.deepcopy(a)
    b["perguntas"][0]["contexto"] = []
    result = comparar([a, a], [b, b])
    assert result["status"] == "pass"
    assert result["contexto_perdas"] == ["a"]


def test_gate_reprova_perda_por_caso_mesmo_com_troca_de_acertos():
    from experiments.avaliar_backends import comparar
    a, b = _run(), _run()
    b["perguntas"][0]["recuperados"] = [3]
    b["perguntas"][1]["recuperados"] = [2]
    assert comparar([a, a], [b, b])["status"] == "fail"


@pytest.mark.parametrize("field", ["indice", "configuracao", "cpu_affinity", "threads", "model_revision"])
def test_gate_inconclusivo_se_configuracao_difere(field):
    from experiments.avaliar_backends import comparar
    a, b = _run(), _run()
    b[field] = "diferente"
    assert comparar([a, a], [b, b])["status"] == "inconclusive"


def test_gate_inconclusivo_se_relatorio_incompleto():
    from experiments.avaliar_backends import comparar
    a, b = _run(), _run()
    b["complete"] = False
    assert comparar([a, a], [b, b])["status"] == "inconclusive"
    assert comparar([a], [a, a])["status"] == "inconclusive"


@pytest.mark.parametrize("metric", ["p50", "p95"])
def test_gate_reprova_piora_consistente(metric):
    from experiments.avaliar_backends import comparar
    a, b = _run(), _run()
    b["latencia_ms"][metric] += 1
    assert comparar([a, a], [b, b])["status"] == "fail"


def test_gate_reprova_500_mb():
    from experiments.avaliar_backends import comparar
    a, b = _run(), _run()
    b["rss_kib"]["aquecido"] += 488282
    assert comparar([a, a], [b, b])["status"] == "fail"


def test_gate_inconclusivo_se_caso_duplicado():
    from experiments.avaliar_backends import comparar
    a = _run()
    b = copy.deepcopy(a)
    b["perguntas"].append(copy.deepcopy(b["perguntas"][0]))
    assert comparar([a, a], [b, b])["status"] == "inconclusive"
