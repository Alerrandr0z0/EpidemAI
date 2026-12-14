from types import SimpleNamespace

import pytest

from epidemai.rag.pipeline import RagPipeline


@pytest.mark.parametrize("valor", [-1, float("nan"), float("inf")])
def test_timeout_de_configuracao_precisa_ser_finito_nao_negativo(valor):
    from epidemai.core.config import Settings
    with pytest.raises(ValueError, match="recuperacao_lock_timeout"):
        Settings(recuperacao_lock_timeout=valor)


@pytest.mark.parametrize("metodo", ["buscar", "responder", "responder_stream"])
def test_caminho_producao_nao_espera_indefinidamente_pelo_lock(metodo):
    pipeline = RagPipeline.__new__(RagPipeline)
    pipeline.cfg = SimpleNamespace(recuperacao_lock_timeout=0.01)
    pipeline._retriever = SimpleNamespace(_V=object())
    class LockOcupado:
        def acquire(self, *, timeout):
            assert timeout == 0.01
            return False

    pipeline._lock = LockOcupado()
    with pytest.raises(TimeoutError):
        resultado = getattr(pipeline, metodo)("Pergunta clínica")
        if metodo == "responder_stream":
            next(resultado)


def test_buscar_http_expira_com_lock_real_ocupado():
    import threading
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from epidemai.http import api

    pipeline = RagPipeline.__new__(RagPipeline)
    pipeline.cfg = SimpleNamespace(recuperacao_lock_timeout=0.01)
    pipeline._retriever = SimpleNamespace(_V=object())
    pipeline._lock = threading.Lock()
    app = FastAPI()
    app.include_router(api.router)
    app.dependency_overrides[api.exige_indice] = lambda: pipeline
    pipeline._lock.acquire()
    try:
        resposta = TestClient(app).post("/buscar", json={"mensagem": "teste clínico"})
    finally:
        pipeline._lock.release()
    assert resposta.status_code == 504
