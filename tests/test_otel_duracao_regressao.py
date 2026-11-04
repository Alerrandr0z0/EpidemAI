from epidemai import telemetria


def test_span_envuelve_operacao_sem_atributos_sensiveis(monkeypatch):
    from contextlib import contextmanager
    from opentelemetry import trace

    eventos = []

    class Span:
        def set_attribute(self, chave, valor):
            eventos.append((chave, valor))

    class Tracer:
        @contextmanager
        def start_as_current_span(self, nome, **kwargs):
            assert kwargs == {"record_exception": False, "set_status_on_exception": False}
            eventos.append("inicio")
            yield Span()
            eventos.append("fim")

    monkeypatch.setattr(trace, "get_tracer", lambda _: Tracer())
    with telemetria.span_otel("rag.recuperar", {"texto": "segredo", "hits": 2}):
        eventos.append("operacao")
    assert eventos == ["inicio", ("hits", 2), "operacao", "fim"]


def test_span_recuperacao_inclui_carregamento_embeddings(monkeypatch):
    import threading
    from contextlib import contextmanager
    from types import SimpleNamespace
    from epidemai.pipeline import RagPipeline

    eventos = []

    @contextmanager
    def span(nome, atributos):
        eventos.append("inicio")
        yield
        eventos.append("fim")

    class Retriever:
        _V = None
        def carregar_embeddings(self):
            eventos.append("carregar")
        def buscar(self, *args, **kwargs):
            eventos.append("buscar")
            return []

    p = RagPipeline.__new__(RagPipeline)
    p._retriever = Retriever()
    p._lock = threading.Lock()
    p.cfg = SimpleNamespace()
    monkeypatch.setattr(p, "_identificar_topico_busca", lambda *args: None)
    monkeypatch.setattr(telemetria, "span_otel", span)
    p.recuperar("pergunta", timeout=0.1)
    assert eventos == ["inicio", "carregar", "buscar", "fim"]
