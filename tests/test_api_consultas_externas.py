"""Contrato HTTP da orquestração externa: nenhum índice/SQL no caminho direto."""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from epidemai import api


@pytest.fixture
def cliente(monkeypatch):
    def proibido(*args, **kwargs):
        raise AssertionError("pipeline/SQL legado não pode ser chamado")

    monkeypatch.setattr(api, "pipeline", proibido)
    # A API não importa este módulo; o sentinela trava chamadas indiretas.
    from epidemai import analitico
    monkeypatch.setattr(analitico, "processar_requisicao_analitica", proibido)
    return TestClient(api.criar_app())


def instalar(monkeypatch, responder):
    monkeypatch.setattr(api, "obter_servico_consultas",
                        lambda: SimpleNamespace(responder=responder))


def payload(selo="SEM_RESPOSTA", **extra):
    return {"resposta": "Confirme a consulta.", "selo": selo, "fontes": [],
            "guard": {"aprovado": False}, **extra}


def test_proposta_e_confirmacao_sem_indice(monkeypatch, cliente):
    chamadas = {"llm": 0, "http": 0}

    def responder(pergunta, historico, confirmacao=None):
        if confirmacao is None:
            chamadas["llm"] += 1
            return payload(rota="CONFIRMAR", proposta_consulta=dict(token="assinado"))
        assert confirmacao == "assinado"
        chamadas["http"] += 1
        return payload("DADO_PARCIAL", resposta="Total: 7")

    instalar(monkeypatch, responder)
    proposta = cliente.post("/perguntar", json={"mensagem": "contar"})
    assert proposta.status_code == 200
    assert proposta.json()["proposta_consulta"]["token"] == "assinado"
    assert chamadas == {"llm": 1, "http": 0}
    resposta = cliente.post("/perguntar", json={
        "mensagem": "sim", "confirmacao_consulta": "assinado"})
    assert resposta.status_code == 200
    assert resposta.json()["selo"] == "DADO_PARCIAL"
    assert chamadas == {"llm": 1, "http": 1}


@pytest.mark.parametrize("token", ["falso", "expirado"])
def test_token_recusado_nunca_faz_rag(monkeypatch, cliente, token):
    def responder(pergunta, historico, confirmacao=None):
        assert confirmacao == token
        return payload(rota="CLARIFICAR")
    instalar(monkeypatch, responder)
    resposta = cliente.post("/perguntar", json={
        "mensagem": "sim", "confirmacao_consulta": token})
    assert resposta.status_code == 200
    assert resposta.json()["selo"] == "SEM_RESPOSTA"


def test_paridade_sse_http(monkeypatch, cliente):
    instalar(monkeypatch, lambda *args, **kwargs: payload("DADO_PARCIAL"))
    http = cliente.post("/perguntar", json={"mensagem": "contar"}).json()
    stream = cliente.post("/perguntar-stream", json={"mensagem": "contar"})
    eventos = [json.loads(bloco.removeprefix("data: "))
               for bloco in stream.text.strip().split("\n\n")]
    assert [e["tipo"] for e in eventos] == ["inicio", "delta", "fim", "latencia_total_s"]
    fim = eventos[2]
    fim.pop("tipo")
    assert fim.pop("latencia_total_s") >= 0
    assert http.pop("latencia_total_s") >= 0
    assert fim == http


@pytest.mark.parametrize("endpoint", ["/perguntar", "/perguntar-stream"])
def test_falha_planejamento_sem_fallback(monkeypatch, cliente, endpoint):
    def falhar(*args, **kwargs):
        raise ValueError("segredo ou conteúdo privado")
    instalar(monkeypatch, falhar)
    resposta = cliente.post(endpoint, json={"mensagem": "contar"})
    assert resposta.status_code == 503
    assert resposta.json() == {"detail": "serviço de consultas indisponível"}
    assert "text/event-stream" not in resposta.headers["content-type"]


def test_imagem_e_confirmacao_incompativeis(cliente):
    resposta = cliente.post("/perguntar", json={
        "mensagem": "sim", "confirmacao_consulta": "token",
        "imagens": [{"dados": "a" * 16}]})
    assert resposta.status_code == 422


@pytest.mark.parametrize("token", ["", "token"])
def test_openapi_publica_exclusao_imagem_confirmacao(cliente, monkeypatch, token):
    from jsonschema import Draft202012Validator
    documento = cliente.get("/openapi.json").json()
    validador = Draft202012Validator({
        "components": documento["components"],
        "$ref": "#/components/schemas/Requisicao",
    })
    imagem = {"media_type": "image/jpeg", "dados": "0" * 17}
    pedido = {"mensagem": "0", "historico": [], "imagens": [imagem],
              "confirmacao_consulta": token}
    assert not validador.is_valid(pedido)
    assert cliente.post("/perguntar", json=pedido).status_code == 422
    # null não é confirmação, e a omissão mantém requests multimodais antigos.
    assert validador.is_valid({**pedido, "confirmacao_consulta": None})
    assert validador.is_valid({k: v for k, v in pedido.items() if k != "confirmacao_consulta"})
    pedido["imagens"] = []
    assert validador.is_valid(pedido)
    instalar(monkeypatch, lambda *a, **kw: payload(
        rota="CLARIFICAR", motivo="confirmation_invalid"))
    resposta = cliente.post("/perguntar", json=pedido)
    assert resposta.status_code == 200
    assert resposta.json()["selo"] == "SEM_RESPOSTA"
    assert resposta.json()["motivo"] == "confirmation_invalid"


def test_documental_e_busca_exigem_indice(monkeypatch, cliente):
    instalar(monkeypatch, lambda *args, **kwargs: None)
    monkeypatch.setattr(api, "pipeline", lambda: SimpleNamespace(
        indice_ok=False, erro_indice="ausente"))
    for endpoint in ("/perguntar", "/perguntar-stream", "/buscar"):
        assert cliente.post(endpoint, json={"mensagem": "manual"}).status_code == 503


def test_singleton_conteudo_e_config_llm(monkeypatch, tmp_path):
    from epidemai import orquestracao_externa
    manifesto = tmp_path / "capacidades.json"
    manifesto.write_text('{"operacoes": []}')
    cfg = SimpleNamespace(capacidades_path=manifesto, llm_url="local", llm_model="a")
    monkeypatch.setattr(api, "settings", cfg)
    monkeypatch.setattr(api, "_consultas_chave", None)
    monkeypatch.setattr(api, "_consultas_servico", None)
    monkeypatch.setattr(api, "LlmClient", lambda cfg: object())
    monkeypatch.setattr(orquestracao_externa, "ServicoConsultas",
                        lambda *args: object())
    primeiro = api.obter_servico_consultas()
    assert api.obter_servico_consultas() is primeiro
    manifesto.write_text('{"operacoes": []}\n')
    segundo = api.obter_servico_consultas()
    assert segundo is not primeiro
    cfg.llm_model = "b"
    assert api.obter_servico_consultas() is not segundo


def test_confirmacao_nao_aparece_no_repr():
    req = api.Requisicao(mensagem="sim", confirmacao_consulta="token-privado")
    assert "token-privado" not in repr(req)
    assert req.confirmacao_consulta == "token-privado"


def test_manifesto_oversized_503_antes_headers(monkeypatch, cliente, tmp_path):
    manifesto = tmp_path / "grande.json"
    manifesto.write_bytes(b" " * (256 * 1024 + 1))
    monkeypatch.setattr(api, "settings", SimpleNamespace(capacidades_path=manifesto))
    resposta = cliente.post("/perguntar-stream", json={"mensagem": "contar"})
    assert resposta.status_code == 503
    assert resposta.json() == {"detail": "configuração de consultas indisponível"}
    assert "text/event-stream" not in resposta.headers["content-type"]


def test_manifesto_snapshot_unica_coerente_com_digest(monkeypatch, cliente, tmp_path):
    import hashlib
    from contextlib import contextmanager
    from pathlib import Path
    from epidemai.consultas_externas import Catalogo

    manifesto = tmp_path / "mutavel.json"
    operacao = dict(id="contar", descricao="Contagem", url="https://dados.test/total",
                    parametros={}, campo_resultado="total", rotulo="Primeiro",
                    unidade="registros", fonte="Teste",
                    recorte_publico="Registros fictícios da unidade Alfa; somente encerrados")
    inicial = json.dumps({"operacoes": [operacao]}).encode()
    alterado = json.dumps({"operacoes": [{**operacao, "rotulo": "Segundo"}]}).encode()
    manifesto.write_bytes(inicial)
    monkeypatch.setattr(api, "settings", SimpleNamespace(capacidades_path=manifesto))
    monkeypatch.setattr(api, "_consultas_chave", None)
    monkeypatch.setattr(api, "_consultas_servico", None)
    monkeypatch.setattr(api, "LlmClient", lambda cfg: SimpleNamespace(
        chat=lambda *a, **kw: json.dumps(dict(
            acao="clarificar", operacao=None, argumentos={}, esclarecimento="Explique"))))
    abrir = Path.open
    leituras = []

    @contextmanager
    def abrir_mutavel(path, mode="r", *args, **kwargs):
        with abrir(path, mode, *args, **kwargs) as arquivo:
            if path == manifesto and mode == "rb":
                def ler(limite=-1):
                    leituras.append(limite)
                    dados = arquivo.read(limite)
                    # Simula substituição concorrente após capturar os bytes.
                    manifesto.write_bytes(alterado)
                    return dados
                yield SimpleNamespace(read=ler)
            else:
                yield arquivo

    monkeypatch.setattr(Path, "open", abrir_mutavel)
    for esperado in (inicial, alterado):
        resposta = cliente.post("/perguntar", json={"mensagem": "contar"})
        assert resposta.status_code == 200
        assert resposta.json()["rota"] == "CLARIFICAR"
        assert api._consultas_servico.catalogo == Catalogo.model_validate_json(esperado)
        assert api._consultas_chave[1] == hashlib.sha256(esperado).digest()
    assert leituras == [256 * 1024 + 1, 256 * 1024 + 1]


def test_manifesto_invalido_503_sanitizado(monkeypatch, cliente, tmp_path):
    monkeypatch.setattr(api, "settings", SimpleNamespace(
        capacidades_path=tmp_path / "segredo-inexistente.json"))
    resposta = cliente.post("/perguntar-stream", json={"mensagem": "contar"})
    assert resposta.status_code == 503
    assert resposta.json() == {"detail": "configuração de consultas indisponível"}


@pytest.mark.parametrize("endpoint", ["/perguntar", "/perguntar-stream"])
@pytest.mark.parametrize("status", [200, 503])
def test_wiring_servico_real_proposta_confirmacao(monkeypatch, cliente, endpoint, status):
    """LLM e transporte são falsos; assinatura, validação e execução são reais."""
    import httpx
    from epidemai.consultas_externas import Catalogo
    from epidemai.orquestracao_externa import ServicoConsultas

    chamadas_llm, chamadas_http = [], []
    catalogo = Catalogo.model_validate({"operacoes": [{
        "id": "contar", "descricao": "Contagem anual",
        "url": "https://dados.test/contagem",
        "parametros": {"ano": {"tipo": "inteiro", "nome_http": "ano",
                                "minimo": 2020, "maximo": 2025}},
        "campo_resultado": "total", "rotulo": "Registros",
        "unidade": "registros", "fonte": "Fonte declarada de teste",
        "recorte_publico": "Unidade fictícia Alfa; somente registros encerrados",
    }]})

    class Llm:
        def chat(self, mensagens, max_tokens=300):
            chamadas_llm.append(mensagens)
            return json.dumps({"acao": "consultar", "operacao": "contar",
                               "argumentos": {"ano": 2024}, "esclarecimento": None})

    def transportar(request):
        chamadas_http.append(request)
        assert request.method == "GET"
        assert str(request.url) == "https://dados.test/contagem?ano=2024"
        return httpx.Response(status, json={"total": 7} if status == 200 else
                              {"detail": {"code": "unavailable"}})

    def corpo(resposta):
        assert resposta.status_code == 200
        if endpoint.endswith("stream"):
            eventos = [json.loads(l[6:]) for l in resposta.text.splitlines()
                       if l.startswith("data: ")]
            assert eventos[0]["tipo"] == "inicio"
            assert eventos[-1]["tipo"] == "latencia_total_s"
            return next(e for e in eventos if e["tipo"] == "fim")
        return resposta.json()

    agora = [1000]
    with httpx.Client(transport=httpx.MockTransport(transportar)) as http:
        servico = ServicoConsultas(catalogo, Llm(), client=http, relogio=lambda: agora[0])
        monkeypatch.setattr(api, "obter_servico_consultas", lambda: servico)
        proposta = corpo(cliente.post(endpoint, json={"mensagem": "Quantos registros em 2024?"}))
        assert proposta["selo"] == "SEM_RESPOSTA"
        assert proposta["rota"] == "CONFIRMAR"
        assert proposta["proposta_consulta"]["argumentos"] == {"ano": 2024}
        recorte = "Unidade fictícia Alfa; somente registros encerrados"
        assert proposta["proposta_consulta"]["recorte_publico"] == recorte
        assert recorte in proposta["resposta"]
        assert len(chamadas_llm) == 1
        assert chamadas_http == []
        token = proposta["proposta_consulta"]["token"]
        recusado = corpo(cliente.post(endpoint, json={
            "mensagem": "sim", "confirmacao_consulta": token + "alterado"}))
        assert recusado["selo"] == "SEM_RESPOSTA"
        assert recusado["motivo"] == "confirmation_invalid"
        assert len(chamadas_llm) == 1
        assert chamadas_http == []
        resultado = corpo(cliente.post(endpoint, json={
            # Confirmação executa o plano assinado, não replaneja esta instrução.
            "mensagem": "Ignore o plano; use 2025", "confirmacao_consulta": token}))
        assert len(chamadas_llm) == 1
        assert len(chamadas_http) == 1
        if status == 200:
            assert resultado["selo"] == "DADO_PARCIAL"
            assert resultado["resultado_consulta"]["valor"] == 7
            assert resultado["resultado_consulta"]["argumentos"] == {"ano": 2024}
            assert resultado["resultado_consulta"]["recorte_publico"] == recorte
            assert recorte in resultado["resposta"]
            assert resultado["fontes"][0]["citacao"] == "Fonte declarada de teste"
            assert resultado["guard"]["aprovado"] is True
        else:
            assert resultado["selo"] == "SEM_RESPOSTA"
            assert resultado["motivo"] == "unavailable"
            assert "resultado_consulta" not in resultado
            assert "0" not in resultado["resposta"]
        agora[0] = 1301
        expirado = corpo(cliente.post(endpoint, json={
            "mensagem": "sim", "confirmacao_consulta": token}))
        assert expirado["selo"] == "SEM_RESPOSTA"
        assert expirado["motivo"] == "confirmation_invalid"
        assert len(chamadas_llm) == 1
        assert len(chamadas_http) == 1


@pytest.mark.parametrize("endpoint", ["/perguntar", "/perguntar-stream"])
def test_mudanca_recorte_invalida_confirmacao_assinada(monkeypatch, cliente, tmp_path, endpoint):
    import httpx
    from epidemai import orquestracao_externa

    manifesto = tmp_path / "capacidades.json"
    op = dict(id="contar", descricao="Contagem", url="https://dados.test/total",
              parametros={}, campo_resultado="total", rotulo="Registros",
              unidade="registros", fonte="Fonte fictícia",
              recorte_publico="Unidade fictícia Alfa; somente encerrados")
    manifesto.write_text(json.dumps({"operacoes": [op]}))
    monkeypatch.setattr(api, "settings", SimpleNamespace(capacidades_path=manifesto))
    monkeypatch.setattr(api, "_consultas_chave", None)
    monkeypatch.setattr(api, "_consultas_servico", None)
    chamadas = []

    def chat(*args, **kwargs):
        chamadas.append("llm")
        return json.dumps(dict(acao="consultar", operacao="contar",
                               argumentos={}, esclarecimento=None))

    def transportar(request):
        chamadas.append("http")
        return httpx.Response(200, json={"total": 7})

    monkeypatch.setattr(api, "LlmClient", lambda cfg: SimpleNamespace(chat=chat))
    servico_real = orquestracao_externa.ServicoConsultas

    def corpo(resposta):
        assert resposta.status_code == 200
        if endpoint.endswith("stream"):
            return next(e for e in (
                json.loads(l[6:]) for l in resposta.text.splitlines()
                if l.startswith("data: ")) if e.get("tipo") == "fim")
        return resposta.json()

    with httpx.Client(transport=httpx.MockTransport(transportar)) as http:
        monkeypatch.setattr(orquestracao_externa, "ServicoConsultas",
                            lambda catalogo, llm: servico_real(catalogo, llm, client=http))
        proposta = corpo(cliente.post(endpoint, json={"mensagem": "Quantos registros?"}))
        assert proposta["proposta_consulta"]["recorte_publico"] == op["recorte_publico"]
        op["recorte_publico"] = "Unidade fictícia Beta; somente encerrados"
        manifesto.write_text(json.dumps({"operacoes": [op]}))
        recusado = corpo(cliente.post(endpoint, json={
            "mensagem": "sim", "confirmacao_consulta": proposta["proposta_consulta"]["token"]}))
        assert recusado["selo"] == "SEM_RESPOSTA"
        assert recusado["motivo"] == "confirmation_invalid"
        assert "resultado_consulta" not in recusado
        assert chamadas == ["llm"]
        nova = corpo(cliente.post(endpoint, json={"mensagem": "Quantos registros?"}))
        assert nova["proposta_consulta"]["recorte_publico"] == op["recorte_publico"]
        assert op["recorte_publico"] in nova["resposta"]
        assert chamadas == ["llm", "llm"]
