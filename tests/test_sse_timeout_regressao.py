import json
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from epidemai.http import api


def test_stream_timeout_e_evento_sem_detalhes_da_excecao(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(api, "obter_servico_consultas", lambda: SimpleNamespace(
        responder=lambda *args, **kwargs: None))
    app = FastAPI()
    app.include_router(api.router)
    pipeline = MagicMock()
    pipeline.indice_ok = True

    def stream(*args, **kwargs):
        raise TimeoutError("texto clínico sigiloso")
        yield

    pipeline.responder_stream.side_effect = stream
    monkeypatch.setattr(api, "pipeline", lambda: pipeline)
    resposta = TestClient(app).post("/perguntar-stream", json={"mensagem": "Quais os sinais de SRAG?"})
    eventos = [json.loads(linha[6:]) for linha in resposta.text.splitlines() if linha.startswith("data: ")]
    assert resposta.status_code == 200
    assert eventos[0]["tipo"] == "erro"
    assert eventos[0]["codigo"] == "timeout_recuperacao"
    assert "texto clínico sigiloso" not in resposta.text
