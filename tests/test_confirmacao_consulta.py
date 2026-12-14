import base64
import hmac
import json

import httpx
import pytest

from epidemai.consultas.catalogo import Catalogo
from epidemai.consultas.orquestrador import ServicoConsultas


class LLM:
    def __init__(self, acao="consultar"):
        self.calls = 0
        self.acao = acao

    def chat(self, messages, max_tokens):
        self.calls += 1
        prompt = messages[0]["content"]
        for privado in ("nome_http", "campo_resultado", "https://", "fixos"):
            assert privado not in prompt
        return json.dumps(dict(acao=self.acao,
                               operacao="livros" if self.acao == "consultar" else None,
                               argumentos={"ano": 2023} if self.acao == "consultar" else {},
                               esclarecimento=None if self.acao != "clarificar" else "URL secreta"))


@pytest.fixture
def setup():
    cat = Catalogo.model_validate({"operacoes": [{
        "id": "livros", "descricao": "Contagem municipal de livros, não de leitores",
        "recorte_publico": "Acervo ativo municipal; ano de aquisição.",
        "url": "https://example.test/summary", "parametros": {
            "ano": {"tipo": "inteiro", "nome_http": "year"}},
        "campo_resultado": "total", "rotulo": "Livros", "unidade": "livros",
        "fonte": "Biblioteca"}]})
    calls = []
    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"total": 12, "segredo": 999})
    client = httpx.Client(transport=httpx.MockTransport(handle))
    llm = LLM()
    clock = [1000.0]
    service = ServicoConsultas(cat, llm, client=client, segredo=b"a" * 32,
                              relogio=lambda: clock[0])
    yield service, cat, llm, calls, clock, client
    client.close()


def proposta(service):
    return service.responder("livros em 2023 com filtros não representados", [])


def test_propor_e_confirmar(setup):
    service, cat, llm, calls, clock, client = setup
    response = proposta(service)
    assert response["selo"] == "SEM_RESPOSTA"
    assert response["rota"] == "CONFIRMAR"
    assert "Outros filtros mencionados na pergunta NÃO foram validados" in response["resposta"]
    assert "não de leitores" in response["resposta"]
    assert calls == []
    item = response["proposta_consulta"]
    assert item["expira_em"] == 1300
    result = service.responder("agora use 2024", [], confirmacao=item["token"])
    assert len(calls) == 1
    assert dict(calls[0].url.params) == {"year": "2023"}
    assert llm.calls == 1
    assert result["selo"] == "DADO_PARCIAL"
    assert result["resultado_consulta"]["valor"] == 12
    assert "**12 livros**" in result["resposta"]
    assert "999" not in result["resposta"]
    assert "https://" not in result["resposta"]
    assert "Corte/completude não disponibilizados neste contrato" in result["guard"]["aviso"]


def test_fixos_publicos_e_qualidade(setup):
    service, cat, llm, calls, clock, client = setup
    data = cat.model_dump()
    data["operacoes"][0]["fixos"] = {"base": "active"}
    data["operacoes"][0]["campos_qualidade"] = {
        "corte": "cut", "completude": "complete", "avisos": "warnings"}
    service.catalogo = Catalogo.model_validate(data)
    proposal = proposta(service)
    assert proposal["proposta_consulta"]["recorte_publico"] == data["operacoes"][0]["recorte_publico"]
    assert "Acervo ativo municipal" in proposal["resposta"]
    assert "base" not in proposal["resposta"]
    def handle(request):
        assert request.url.params["base"] == "active"
        return httpx.Response(200, json={
            "total": 12, "cut": "2026-01-01", "complete": False,
            "warnings": ["<script>alert(1)</script>"], "segredo": 999})
    with httpx.Client(transport=httpx.MockTransport(handle)) as metadata:
        service.client = metadata
        result = service.responder("", [], proposal["proposta_consulta"]["token"])
    assert result["selo"] == "DADO_PARCIAL"
    assert result["resultado_consulta"]["qualidade"]["completude"] is False
    assert "2026-01-01" in result["resposta"]
    assert "<script>" not in result["resposta"]
    assert "não informados" not in result["guard"]["aviso"]
    assert "999" not in str(result)


def test_qualidade_mapeada_ausente(setup):
    service, cat, llm, calls, clock, client = setup
    data = cat.model_dump()
    data["operacoes"][0]["campos_qualidade"] = {
        "corte": "cut", "completude": "complete"}
    service.catalogo = Catalogo.model_validate(data)
    token = proposta(service)["proposta_consulta"]["token"]
    result = service.responder("", [], token)
    assert result["resultado_consulta"]["qualidade"] == {}
    assert "Corte não informado na resposta" in result["guard"]["aviso"]
    assert "Completude não informado na resposta" in result["guard"]["aviso"]
    assert "não disponibilizados neste contrato" not in result["resposta"]


def test_recorte_publico_vinculado_ao_token(setup):
    service, cat, llm, calls, clock, client = setup
    token = proposta(service)["proposta_consulta"]["token"]
    data = cat.model_dump()
    data["operacoes"][0]["recorte_publico"] = "Outro território e outra base."
    service.catalogo = Catalogo.model_validate(data)
    assert service.responder("", [], token)["motivo"] == "confirmation_invalid"
    assert calls == []


@pytest.mark.parametrize("invalidacao", ["assinatura", "payload", "expired",
                                        "catalogo", "removida", "restart",
                                        "grande", "tipo"])
def test_confirmacao_invalida(setup, invalidacao):
    service, cat, llm, calls, clock, client = setup
    token = proposta(service)["proposta_consulta"]["token"]
    if invalidacao == "assinatura":
        token = token.split(".")[0] + "." + "A" * 43
    elif invalidacao == "payload":
        payload, sig = token.split(".")
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        data["args"]["ano"] = 2024
        token = base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=") + "." + sig
    elif invalidacao == "expired":
        clock[0] = 1300
    elif invalidacao == "catalogo":
        cat.operacoes[0].fixos["novo"] = "sim"
    elif invalidacao == "removida":
        cat.operacoes.clear()
    elif invalidacao == "restart":
        service = ServicoConsultas(cat, llm, client=client, relogio=lambda: clock[0])
    elif invalidacao == "grande":
        token = "a" * 8193
    else:
        token = {"argumentos": {"ano": 2024}}
    result = service.responder("confirma", [], confirmacao=token)
    assert result["motivo"] == "confirmation_invalid"
    assert result["selo"] == "SEM_RESPOSTA"
    assert llm.calls == 1
    assert calls == []


@pytest.mark.parametrize("status,detail,code", [
    (403, {}, "denied"), (503, {"code": "cache_degraded"}, "cache_degraded"),
    (503, {"code": "SELECT segredo"}, "unavailable"),
])
def test_erros_sem_fallback(setup, status, detail, code):
    service, cat, llm, calls, clock, client = setup
    token = proposta(service)["proposta_consulta"]["token"]
    with httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(status, json={"detail": detail})
    )) as erro_client:
        service.client = erro_client
        result = service.responder("", [], confirmacao=token)
    assert result["motivo"] == code
    assert result["selo"] == "SEM_RESPOSTA"
    assert "SELECT" not in str(result)
    assert llm.calls == 1


def test_documental_e_clarificar(setup):
    service, cat, llm, calls, clock, client = setup
    llm.acao = "documental"
    assert service.responder("explique", []) is None
    llm.acao = "clarificar"
    result = service.responder("?", [])
    assert result["rota"] == "CLARIFICAR"
    assert "secreta" not in str(result)
    assert calls == []


def test_planejamento_invalido_nao_documental(setup):
    service, cat, llm, calls, clock, client = setup
    llm.acao = "invalida"
    assert service.responder("?", [])["rota"] == "CLARIFICAR"
    assert calls == []


def test_replay_leitura_permitido(setup):
    service, cat, llm, calls, clock, client = setup
    token = proposta(service)["proposta_consulta"]["token"]
    for _ in range(2):
        assert service.responder("", [], confirmacao=token)["selo"] == "DADO_PARCIAL"
    assert len(calls) == 2
    assert llm.calls == 1


@pytest.mark.parametrize("patch", [
    {"extra": True}, {"exp": True}, {"exp": float("inf")},
    {"exp": float("nan")}, {"exp": 1400}, {"args": {"ano": True}},
    {"args": {}}, {"args": {"ano": 2023, "extra": 1}},
    {"operacao": "removida"}, {"digestcatalog": "incorreto"},
])
def test_schema_e_revalidacao_mesmo_com_assinatura(setup, patch):
    service, cat, llm, calls, clock, client = setup
    token = proposta(service)["proposta_consulta"]["token"]
    corpo = token.split(".")[0]
    payload = json.loads(base64.urlsafe_b64decode(corpo + "=" * (-len(corpo) % 4)))
    payload.update(patch)
    corpo = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    sig = base64.urlsafe_b64encode(
        hmac.digest(b"a" * 32, corpo.encode(), "sha256")).decode().rstrip("=")
    result = service.responder("", [], confirmacao=corpo + "." + sig)
    assert result["motivo"] == "confirmation_invalid"
    assert calls == []
    assert llm.calls == 1


def test_url_compoe_digest(setup):
    service, cat, llm, calls, clock, client = setup
    token = proposta(service)["proposta_consulta"]["token"]
    data = cat.model_dump()
    data["operacoes"][0]["url"] = "https://outro.test/summary"
    service.catalogo = Catalogo.model_validate(data)
    assert service.responder("", [], confirmacao=token)["motivo"] == "confirmation_invalid"
    assert calls == []


@pytest.mark.parametrize("agora", [float("nan"), float("inf"), True])
def test_relogio_invalido(setup, agora):
    service, cat, llm, calls, clock, client = setup
    token = proposta(service)["proposta_consulta"]["token"]
    clock[0] = agora
    assert service.responder("", [], confirmacao=token)["motivo"] == "confirmation_invalid"
    assert calls == []
