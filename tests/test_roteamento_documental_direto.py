"""Fast path sintático estreito, sem classificador semântico nem inferência viva."""
import json
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from epidemai.consultas import orquestrador as orquestracao_externa
from epidemai.consultas.catalogo import Catalogo
from epidemai.consultas.orquestrador import ServicoConsultas
from epidemai.http import api


@pytest.fixture
def servico():
    catalogo = Catalogo.model_validate({"operacoes": [{
        "id": "contar", "descricao": "Contagem fictícia",
        "url": "https://dados.test/total", "parametros": {},
        "campo_resultado": "total", "rotulo": "Registros",
        "unidade": "registros", "fonte": "Fonte fictícia",
        "recorte_publico": "Unidade fictícia Alfa; somente encerrados",
    }]})
    llm = Mock()
    llm.chat.side_effect = RuntimeError("planejador indisponível")
    return ServicoConsultas(catalogo, llm)


POSITIVOS = [
    "O que é SRAG?", "O que é fotossíntese?", "Defina publicação.",
    "O que é SRAG", "Defina publicação", " \tO QUE É ÁGUA? \n",
    " deFINA árvore. ", "O que e\u0301 fotossi\u0301ntese?",
]
NEGATIVOS = [
    "O que é uma semana epidemiológica?", "O que é incidência em 2024?",
    "O que é SRAG e quantas notificações houve em 2024?",
    "Defina incidência e conte os casos.", "Qual é a incidência?",
    "Quantos livros em 2024?", "O que é 123?", "Defina foo_bar.",
    "Defina X-Y.", "O que é SRAG? Quantas houve?", "O que é SRAG em 2024?",
    "O que é <html>?", "", "O que é SRAG.", "Defina SRAG?",
]


@pytest.mark.parametrize("pergunta", POSITIVOS)
def test_documental_direto_nao_planeja(servico, monkeypatch, pergunta):
    spy = Mock(wraps=orquestracao_externa.planejar)
    monkeypatch.setattr(orquestracao_externa, "planejar", spy)
    assert servico.responder(pergunta, []) is None
    spy.assert_not_called()
    servico.llm.chat.assert_not_called()


@pytest.mark.parametrize("pergunta", NEGATIVOS)
def test_fora_da_sintaxe_mantem_planejamento(servico, monkeypatch, pergunta):
    spy = Mock(wraps=orquestracao_externa.planejar)
    monkeypatch.setattr(orquestracao_externa, "planejar", spy)
    resposta = servico.responder(pergunta, [])
    assert resposta["rota"] == "CLARIFICAR"
    assert resposta["motivo"] == "clarification_required"
    spy.assert_called_once_with(pergunta, [], servico.catalogo, servico.llm)
    servico.llm.chat.assert_called_once()


def test_historico_impede_fastpath(servico, monkeypatch):
    historico = [{"role": "user", "content": "contexto"}]
    spy = Mock(wraps=orquestracao_externa.planejar)
    monkeypatch.setattr(orquestracao_externa, "planejar", spy)
    assert servico.responder("O que é SRAG?", historico)["rota"] == "CLARIFICAR"
    spy.assert_called_once_with("O que é SRAG?", historico, servico.catalogo, servico.llm)


@pytest.mark.parametrize("valido", [False, True])
def test_confirmacao_precede_fastpath(servico, monkeypatch, valido):
    planejar = Mock(side_effect=AssertionError("não deve planejar"))
    monkeypatch.setattr(orquestracao_externa, "planejar", planejar)
    fastpath = Mock(side_effect=AssertionError("token não passa pelo fast path"))
    monkeypatch.setattr(orquestracao_externa, "_documental_direto", fastpath)
    token = servico._assinar("contar", {})[0] if valido else "invalido"
    chamadas = []

    def transporte(request):
        chamadas.append(request)
        return httpx.Response(200, json={"total": 7})

    with httpx.Client(transport=httpx.MockTransport(transporte)) as client:
        servico.client = client
        resposta = servico.responder("O que é SRAG?", [], token)
    assert resposta["motivo"] == ("consulta_confirmada" if valido else "confirmation_invalid")
    assert len(chamadas) == int(valido)
    planejar.assert_not_called()
    fastpath.assert_not_called()
    servico.llm.chat.assert_not_called()


@pytest.mark.parametrize("pergunta,documental", [
    ("O que é SRAG?", True),
    ("Quantos livros em 2024?", False),
    ("O que é SRAG e quantas notificações houve em 2024?", False),
])
def test_catalogo_vazio_independente_do_documental(servico, monkeypatch, pergunta, documental):
    servico.catalogo = Catalogo(operacoes=[])
    spy = Mock(wraps=orquestracao_externa.planejar)
    monkeypatch.setattr(orquestracao_externa, "planejar", spy)
    resposta = servico.responder(pergunta, [])
    if documental:
        assert resposta is None
        spy.assert_not_called()
        servico.llm.chat.assert_not_called()
    else:
        assert resposta["rota"] == "CLARIFICAR"
        spy.assert_called_once_with(pergunta, [], servico.catalogo, servico.llm)


@pytest.mark.parametrize("com_catalogo", [True, False])
def test_http_sse_documental_sem_planejamento(servico, monkeypatch, com_catalogo):
    if not com_catalogo:
        servico.catalogo = Catalogo(operacoes=[])
    rag_llm = Mock(return_value="Definição documental fictícia")
    provedor = Mock(side_effect=AssertionError("provedor não autorizado"))
    servico.client = provedor
    planejar = Mock(wraps=orquestracao_externa.planejar)
    monkeypatch.setattr(orquestracao_externa, "planejar", planejar)

    class Rag:
        indice_ok = True

        def responder(self, pergunta, historico, **kwargs):
            assert pergunta == "O que é SRAG?"
            return {"resposta": rag_llm(), "selo": "DOCUMENTAL_TESTE",
                    "fontes": [], "guard": {"aprovado": True},
                    "recuperacao": {"n_hits": 0}}

        def responder_stream(self, pergunta, historico, **kwargs):
            resposta = self.responder(pergunta, historico, **kwargs)
            yield {"tipo": "inicio"}
            yield {"tipo": "delta", "texto": resposta["resposta"]}
            yield {"tipo": "fim", **resposta}

    monkeypatch.setattr(api, "pipeline", lambda: Rag())
    monkeypatch.setattr(api, "obter_servico_consultas", lambda: servico)
    cliente = TestClient(api.criar_app())
    http = cliente.post("/perguntar", json={"mensagem": "O que é SRAG?"})
    assert http.status_code == 200
    corpo = http.json()
    assert corpo["selo"] == "DOCUMENTAL_TESTE"
    assert corpo["resposta"] == "Definição documental fictícia"
    assert rag_llm.call_count == 1
    stream = cliente.post("/perguntar-stream", json={"mensagem": "O que é SRAG?"})
    assert stream.status_code == 200
    eventos = [json.loads(l[6:]) for l in stream.text.splitlines() if l.startswith("data: ")]
    fim = next(e for e in eventos if e["tipo"] == "fim")
    fim.pop("tipo")
    corpo.pop("latencia_total_s")
    assert fim == corpo
    assert "proposta_consulta" not in corpo
    assert rag_llm.call_count == 2
    planejar.assert_not_called()
    servico.llm.chat.assert_not_called()
    provedor.assert_not_called()
    # Quantitativo/misto e confirmação inválida não podem chegar ao RAG.
    for mensagem, extra in [
        ("Quantos livros em 2024?", {}),
        ("O que é SRAG e quantas notificações houve em 2024?", {}),
        ("O que é SRAG?", {"confirmacao_consulta": "invalido"}),
    ]:
        for endpoint in ("/perguntar", "/perguntar-stream"):
            resposta = cliente.post(endpoint, json={"mensagem": mensagem, **extra})
            assert resposta.status_code == 200
            assert "CLARIFICAR" in resposta.text
    assert planejar.call_count == 4
    assert rag_llm.call_count == 2
    provedor.assert_not_called()
