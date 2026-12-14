"""Testes contratuais de API e timeout de admissão (Schemathesis / Dublês)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch
import pytest
import schemathesis
from fastapi import FastAPI
from fastapi.testclient import TestClient

from epidemai.http.api import router
from epidemai.rag.pipeline import RagPipeline

# App leve para testes contratuais sem rodar o lifespan real
app_teste = FastAPI(title="EpidemAI Teste")
app_teste.include_router(router)


@pytest.fixture
def cliente():
    return TestClient(app_teste)


def test_timeout_recuperacao_em_buscar_retorna_504(cliente, monkeypatch):
    from epidemai.http import api

    duble_pipeline = MagicMock(spec=RagPipeline)
    duble_pipeline.indice_ok = True
    duble_pipeline.buscar.side_effect = TimeoutError("tempo limite para acesso à recuperação RAG excedido")

    monkeypatch.setattr(api, "pipeline", lambda: duble_pipeline)

    resp = cliente.post("/buscar", json={"mensagem": "Qualquer pergunta clínica"})
    assert resp.status_code == 504
    assert "timeout na recuperação RAG" in resp.json()["detail"]


def test_timeout_recuperacao_em_perguntar_retorna_504(cliente, monkeypatch):
    from epidemai.http import api
    from types import SimpleNamespace

    monkeypatch.setattr(api, "obter_servico_consultas",
                        lambda: SimpleNamespace(responder=lambda *a, **kw: None))

    duble_pipeline = MagicMock(spec=RagPipeline)
    duble_pipeline.indice_ok = True
    duble_pipeline.responder.side_effect = TimeoutError("tempo limite para acesso à recuperação RAG excedido")

    monkeypatch.setattr(api, "pipeline", lambda: duble_pipeline)

    resp = cliente.post("/perguntar", json={"mensagem": "O que é influenza?"})
    assert resp.status_code == 504
    assert "timeout na recuperação RAG" in resp.json()["detail"]


schema = schemathesis.openapi.from_asgi("/openapi.json", app_teste)


@schema.include(path="/health").parametrize()
def test_contrato_schemathesis_health_sem_500(case):
    response = case.call()
    assert response.status_code != 500


@schema.include(path="/buscar").parametrize()
def test_contrato_schemathesis_buscar_sem_500_ou_nao_tratado(case):
    duble_pipeline = MagicMock(spec=RagPipeline)
    duble_pipeline.indice_ok = True
    duble_pipeline.buscar.return_value = {
        "pergunta": "teste",
        "pergunta_ancorada": "teste",
        "contexto": "",
        "n_hits": 0,
        "blocos": [],
        "chunks": [],
    }
    with patch("epidemai.http.api.pipeline", return_value=duble_pipeline):
        response = case.call()
        assert response.status_code != 500


@schema.include(path="/perguntar").parametrize()
def test_contrato_schemathesis_perguntar_sem_erro_interno(case):
    from types import SimpleNamespace

    pipeline = MagicMock(spec=RagPipeline)
    pipeline.indice_ok = True
    pipeline.responder.return_value = {
        "resposta": "Sem evidência", "selo": "SEM_RESPOSTA",
        "guard": {"aprovado": True}, "recuperacao": {"n_hits": 0}, "fontes": [],
    }
    with patch("epidemai.http.api.pipeline", return_value=pipeline), patch(
        "epidemai.http.api.obter_servico_consultas",
        return_value=SimpleNamespace(responder=lambda *a, **kw: None),
    ):
        response = case.call()
        assert response.status_code != 500
        if response.status_code in (200, 422):
            case.validate_response(response)
