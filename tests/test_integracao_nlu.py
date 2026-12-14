from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from epidemai.http import api
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU


@pytest.mark.parametrize("rota", ["/perguntar", "/perguntar-stream"])
def test_http_uma_inferencia_recusa_zero_sql(monkeypatch, rota):
    chamadas = []
    texto = "Quantos casos em 2022?"

    def responder(pergunta, historico, confirmacao=None):
        chamadas.append((pergunta, historico))
        return {"selo": "SEM_RESPOSTA", "rota": "CLARIFICAR",
                "resposta": "Esclareça o pedido.", "fontes": [], "guard": {"aprovado": True}}

    monkeypatch.setattr(api, "obter_servico_consultas",
                        lambda: SimpleNamespace(responder=responder))

    def proibido(*args, **kwargs):
        raise AssertionError("pipeline documental proibido")

    monkeypatch.setattr(api, "pipeline", proibido)
    r = TestClient(api.criar_app()).post(rota, json={"mensagem": texto})
    assert r.status_code == 200
    assert len(chamadas) == 1
    if rota.endswith("stream"):
        assert '"tipo":"inicio"' in r.text or '"tipo": "inicio"' in r.text
        assert '"tipo":"fim"' in r.text or '"tipo": "fim"' in r.text
    else:
        assert r.json()["selo"] == "SEM_RESPOSTA"


def test_health_sem_modelo_e_falha_tecnica_503(monkeypatch):
    def indisponivel():
        raise RuntimeError("offline")

    monkeypatch.setattr(api, "obter_servico_consultas", indisponivel)
    cliente = TestClient(api.criar_app())
    assert cliente.get("/health").status_code == 200
    for rota in ("/perguntar", "/perguntar-stream"):
        r = cliente.post(rota, json={"mensagem": "Quantos casos em 2022?"})
        assert r.status_code == 503
        assert r.json()["detail"] == "serviço de consultas indisponível"


def test_contrato_anotacao_nlu_sem_modulos_legados():
    texto = "Quantos casos em 2022? E os óbitos?"
    comp0 = "Quantos casos em 2022"
    comp1 = "E os óbitos"
    ini1 = texto.index(comp1)
    anot = AnotacaoNLU(
        versao="2.0.0",
        id="nlu_clean_1",
        familia_id="fam_nlu_clean_1",
        entrada={"pergunta": texto, "historico": []},
        componentes=[
            {
                "id": "c0",
                "trecho": {"fonte": "pergunta", "inicio": 0, "fim": len(comp0), "texto": comp0},
                "decisao": "executar",
                "depende_de": [],
            },
            {
                "id": "c1",
                "trecho": {"fonte": "pergunta", "inicio": ini1, "fim": ini1 + len(comp1), "texto": comp1},
                "decisao": "executar",
                "depende_de": ["c0"],
            },
        ],
        esclarecimento=None,
    )
    assert len(anot.componentes) == 2
    assert anot.componentes[1].depende_de == ["c0"]
