"""
Fronteira HTTP externa sem acoplamento ao analítico experimental legado.

O HTTP não calcula letalidade, não herda filtros e não consulta SQL. O catálogo
vazio desta fixture exige esclarecer; perguntas conceituais seguem para o RAG.
"""
from __future__ import annotations

import json
import pytest
from fastapi.testclient import TestClient

from epidemai.http.api import app


class DublePipeline:
    indice_ok = True
    erro_indice = ""

    def responder(self, pergunta, historico=None, midia=None):
        assert pergunta == "Qual a definição de Síndrome Respiratória Aguda Grave?", "fallback RAG proibido"
        return {
            "resposta": "Definição documental de SRAG segundo o Guia.",
            "selo": "DOCUMENTAL",
            "fontes": [{"n": 1, "citacao": "Guia MS 2023", "pagina": 10}],
            "guard": {"aprovado": True},
            "recuperacao": {"n_hits": 1, "chunks": []},
        }

    def responder_stream(self, pergunta, historico=None, midia=None):
        assert pergunta == "Qual a definição de Síndrome Respiratória Aguda Grave?", "fallback RAG proibido"
        yield {"tipo": "inicio", "n_hits": 1, "contexto_chars": 100, "fontes": [{"n": 1, "citacao": "Guia MS 2023"}]}
        yield {"tipo": "delta", "texto": "Definição documental de SRAG."}
        yield {"tipo": "fim", "resposta": "Definição documental de SRAG.", "selo": "DOCUMENTAL", "guard": {"aprovado": True}}


@pytest.fixture
def cliente(monkeypatch):
    import httpx
    from epidemai.consultas.catalogo import Catalogo
    from epidemai.consultas.orquestrador import ServicoConsultas
    from epidemai.http import api

    class Llm:
        def chat(self, mensagens, max_tokens=300):
            pergunta = mensagens[-1]["content"]
            if pergunta in ("O que é influenza?", "Qual a definição de Síndrome Respiratória Aguda Grave?"):
                acao = "documental"
            else:
                acao = "clarificar"
            return json.dumps(dict(acao=acao, operacao=None, argumentos={},
                                   esclarecimento="Pedido não suportado." if acao == "clarificar" else None))

    def proibido(*args, **kwargs):
        raise AssertionError("HTTP externo não autorizado")

    transporte = httpx.Client(transport=httpx.MockTransport(proibido))
    servico = ServicoConsultas(Catalogo(operacoes=[]), Llm(), client=transporte)
    monkeypatch.setattr(api, "obter_servico_consultas", lambda: servico)
    monkeypatch.setattr(api, "pipeline", lambda: DublePipeline())
    client = TestClient(app)
    yield client
    transporte.close()
    app.dependency_overrides.clear()


@pytest.fixture
def client(cliente):
    return cliente


@pytest.mark.parametrize("rota", ["/perguntar", "/perguntar-stream"])
def test_indice_indisponivel_nao_bloqueia_consulta_analitica(monkeypatch, rota, cliente):
    from epidemai.http import api

    class SemIndice(DublePipeline):
        indice_ok = False
        erro_indice = "indisponível"

    monkeypatch.setattr(api, "pipeline", lambda: SemIndice())
    client = TestClient(app)
    resp = client.post(rota, json={"mensagem": "Quantos casos de SRAG em Mossoró?"})
    assert resp.status_code == 200
    resp = client.post(rota, json={"mensagem": "O que é influenza?"})
    assert resp.status_code == 503


def test_perguntar_letalidade_acumulada_nao_inventa_dado(cliente):
    """Derivação não declarada não retorna a antiga taxa global."""
    resp = cliente.post("/perguntar", json={"mensagem": "Qual é letalidade acumulada atual?"})
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["selo"] == "SEM_RESPOSTA"
    assert dados["rota"] == "CLARIFICAR"
    assert "29,15%" not in dados["resposta"]
    assert "688" not in dados["resposta"]
    assert "2.360" not in dados["resposta"]
    assert dados["fontes"] == []


def test_perguntar_stream_letalidade_em_mossoro(cliente):
    """'Qual é letalidade acumulada em Mossoró?' em streaming deve emitir início, delta e fim."""
    resp = cliente.post("/perguntar-stream", json={"mensagem": "Qual é letalidade acumulada em Mossoró?"})
    assert resp.status_code == 200
    eventos = []
    for line in resp.iter_lines():
        if line.startswith("data:"):
            payload = line[len("data:"):].strip()
            if payload:
                eventos.append(json.loads(payload))

    tipos = [e["tipo"] for e in eventos if "tipo" in e]
    assert "inicio" in tipos
    assert "delta" in tipos
    assert "fim" in tipos

    fim = next(e for e in eventos if e.get("tipo") == "fim")
    assert fim["selo"] == "SEM_RESPOSTA"
    assert fim["rota"] == "CLARIFICAR"
    assert "29,15%" not in fim["resposta"]


def test_recusa_escopo_dengue_na_2a(cliente):
    """Consulta quantitativa de dengue deve ser recusada com motivo explícito."""
    resp = cliente.post("/perguntar", json={"mensagem": "Quantos casos de dengue em Mossoró em 2024?"})
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["selo"] == "SEM_RESPOSTA"
    assert dados["rota"] == "CLARIFICAR"
    assert dados["fontes"] == []


def test_recusa_escopo_brasil_na_2a(cliente):
    """Consulta quantitativa sobre o Brasil deve ser recusada para a base municipal 2A."""
    resp = cliente.post("/perguntar", json={"mensagem": "Quantos casos de SRAG no Brasil em 2024?"})
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["selo"] == "SEM_RESPOSTA"
    assert dados["rota"] == "CLARIFICAR"
    assert dados["fontes"] == []


def test_pergunta_clinica_vai_para_rag_documental(cliente):
    """Pergunta puramente conceitual ou de conduta continua indo para o RAG documental."""
    resp = cliente.post("/perguntar", json={"mensagem": "Qual a definição de Síndrome Respiratória Aguda Grave?"})
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["selo"] == "DOCUMENTAL"
    assert "Definição documental" in dados["resposta"]


def test_homens_22_anos_alto_do_sumare_nao_emite_taxa_global(cliente):
    """Recorte não declarado não vira zero nem taxa global."""
    resp = cliente.post("/perguntar", json={"mensagem": "Taxa de letalidade dos homens com 22 anos em alto do sumare"})
    assert resp.status_code == 200
    dados = resp.json()
    assert "21,37%" not in dados["resposta"]
    assert dados["selo"] == "SEM_RESPOSTA"
    assert dados["rota"] == "CLARIFICAR"
    assert "Nenhum caso" not in dados["resposta"]
    assert "resultado_consulta" not in dados


def test_filtro_nao_suportado_recusa_explicitamente(cliente):
    """Filtro de comorbidade não disponível deve falhar fechado com aviso educativo."""
    resp = cliente.post("/perguntar", json={"mensagem": "Letalidade de homens diabéticos com 22 anos em alto do sumare"})
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["selo"] == "SEM_RESPOSTA"
    assert dados["rota"] == "CLARIFICAR"
    assert "resultado_consulta" not in dados


def test_recusa_nao_declara_filtros_como_aplicados(cliente):
    """Não declarar falsamente filtros executados quando catálogo não os suporta."""
    resp = cliente.post("/perguntar", json={"mensagem": "Taxa de letalidade dos homens com 22 anos em alto do sumare"})
    assert resp.status_code == 200
    dados = resp.json()
    resp_text = dados["resposta"]
    assert dados["rota"] == "CLARIFICAR"
    assert dados["selo"] == "SEM_RESPOSTA"
    assert "Bairro:" not in resp_text
    assert "Sexo:" not in resp_text
    assert "Idade:" not in resp_text


def test_negacao_ambigua_nao_executa_nem_cai_no_rag(cliente):
    pergunta = "Em todos os casos, não nenhum homem com 22 anos em alto do sumare???"
    resposta = cliente.post("/perguntar", json={"mensagem": pergunta})
    assert resposta.status_code == 200
    dados = resposta.json()
    assert dados["selo"] == "SEM_RESPOSTA"
    assert dados["rota"] == "CLARIFICAR"
    assert "Definição documental" not in dados["resposta"]
    assert "resultado_consulta" not in dados
    assert dados["motivo"] == "clarification_required"


def test_followup_apos_turno_misto_nao_herda_coorte_nem_executa_sql(cliente):
    historico = [
        {"role": "user", "content": "Qual a letalidade de SRAG em mulheres na Nova Betânia? E a vacinação?"},
        {"role": "assistant", "content": "A vacinação não está disponível no catálogo."},
    ]
    resposta = cliente.post("/perguntar", json={
        "mensagem": "Qual foi o principal agente etiológico?", "historico": historico,
    })
    assert resposta.status_code == 200
    dados = resposta.json()
    assert dados["selo"] == "SEM_RESPOSTA"
    assert dados["rota"] == "CLARIFICAR"
    assert "Definição documental" not in dados["resposta"]


def test_pergunta_todos_os_casos_homem_22_anos_alto_do_sumare_nao_cai_no_rag(cliente):
    """Recorte não declarado exige esclarecer, nunca inventa contagem zero."""
    resp = cliente.post("/perguntar", json={"mensagem": "Quantos casos de homem com 22 anos em alto do sumare?"})
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["selo"] == "SEM_RESPOSTA"
    assert "Definição documental" not in dados["resposta"]
    assert dados["rota"] == "CLARIFICAR"
    assert "resultado_consulta" not in dados
    assert "0" not in dados["resposta"]


def test_operacao_ausente_nao_emite_cartao_ou_sintese(cliente):
    """Sem operação declarada não há cartão nem síntese inventados."""
    resp = cliente.post("/perguntar", json={"mensagem": "Taxa de letalidade dos homens com 22 anos em alto do sumare"})
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["rota"] == "CLARIFICAR"
    assert dados["selo"] == "SEM_RESPOSTA"
    assert "###" not in dados["resposta"]
    assert "resultado_consulta" not in dados


def test_perguntar_consultas_erro_registra_telemetria_e_503(monkeypatch):
    """Falha antes dos headers é 503 sanitizado, nunca zero ou fallback."""
    from epidemai.http import api as api_mod

    monkeypatch.setattr(api_mod, "pipeline", lambda: DublePipeline())
    eventos: list[dict] = []

    class TlmDuble:
        def registrar(self, **kw):
            eventos.append(kw)

    def explode(*args, **kwargs):
        raise RuntimeError("falha simulada")

    monkeypatch.setattr(api_mod, "telemetria", TlmDuble())
    monkeypatch.setattr(api_mod, "obter_servico_consultas", explode)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post("/perguntar", json={"mensagem": "Quantos casos de SRAG em Mossoró em 2024?"})
    assert resp.status_code == 503
    assert resp.json() == {"detail": "serviço de consultas indisponível"}
    assert eventos, "Telemetria deve registrar a falha do caminho externo"
    assert eventos[-1].get("concluiu") is False


def test_api_stream_analitico_com_historico(client):
    req_payload = {
        "mensagem": "E quantos casos?",
        "historico": [
            {"role": "user", "content": "Taxa de letalidade dos homens com 22 anos em alto do sumare?"},
            {"role": "assistant", "content": "### 📊 Vigilância Epidemiológica de SRAG\n*Bairro: ALTO DO SUMARE*..."},
        ],
    }
    resp = client.post("/perguntar-stream", json=req_payload)
    assert resp.status_code == 200
    conteudo = resp.text
    assert "data: " in conteudo
    fim = next(json.loads(l[6:]) for l in conteudo.splitlines()
               if l.startswith("data: ") and json.loads(l[6:]).get("tipo") == "fim")
    assert fim["rota"] == "CLARIFICAR"
    assert fim["selo"] == "SEM_RESPOSTA"
    assert "resultado_consulta" not in fim


def test_api_perguntar_analitico_com_historico(client):
    req_payload = {
        "mensagem": "E quantos casos?",
        "historico": [
            {"role": "user", "content": "Taxa de letalidade dos homens com 22 anos em alto do sumare?"},
            {"role": "assistant", "content": "### 📊 Vigilância Epidemiológica de SRAG\n*Bairro: ALTO DO SUMARE*..."},
        ],
    }
    resp = client.post("/perguntar", json=req_payload)
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["selo"] == "SEM_RESPOSTA"
    assert dados["rota"] == "CLARIFICAR"
    assert "resultado_consulta" not in dados


def test_api_perguntar_followup_etiologico(cliente):
    q1 = "Qual a letalidade de SRAG em mulheres na Nova Betânia?"
    res1 = cliente.post("/perguntar", json={"mensagem": q1}).json()
    historico = [
        {"role": "user", "content": q1},
        {"role": "assistant", "content": res1["resposta"]},
    ]
    resp = cliente.post(
        "/perguntar",
        json={
            "mensagem": "Qual foi o principal agente etiológico?",
            "historico": historico,
        },
    )

    assert resp.status_code == 200
    dados = resp.json()
    assert dados["rota"] == "CLARIFICAR"
    assert dados["selo"] == "SEM_RESPOSTA"
    assert "COVID-19" not in dados["resposta"]
    assert "resultado_consulta" not in dados
    assert "meningite" not in dados["resposta"].lower()


def test_api_stream_followup_etiologico(cliente):
    q1 = "Qual a letalidade de SRAG em mulheres na Nova Betânia?"
    res1 = cliente.post("/perguntar", json={"mensagem": q1}).json()
    historico = [
        {"role": "user", "content": q1},
        {"role": "assistant", "content": res1["resposta"]},
    ]
    resp = cliente.post(
        "/perguntar-stream",
        json={
            "mensagem": "Qual foi o principal agente etiológico?",
            "historico": historico,
        },
    )

    assert resp.status_code == 200
    conteudo = resp.text
    assert "data: " in conteudo
    assert "COVID-19" not in conteudo
    assert "CLARIFICAR" in conteudo
    assert "SEM_RESPOSTA" in conteudo
    assert "meningite" not in conteudo.lower()


def test_dialogo_completo_faixa_etaria_e_duplo_followup(cliente):
    """Derivações e turnos mistos não ganham capacidades por contexto."""
    q1 = "Quais são taxa de letalidade entre a faixa 50-60 mulheres no bairro nova betânia? E qual percentagem dos vacinados dessa amostra?"
    res1 = cliente.post("/perguntar", json={"mensagem": q1}).json()

    assert res1["rota"] == "CLARIFICAR"
    assert res1["selo"] == "SEM_RESPOSTA"
    assert "27,27%" not in res1["resposta"]
    assert "resultado_consulta" not in res1

    historico = [
        {"role": "user", "content": q1},
        {"role": "assistant", "content": res1["resposta"]},
    ]
    q2 = (
        "Qual é letalidade de SRAG em mulheres entre a faixa 50-60 no bairro Nova Betânia? "
        "Qual foi o principal agente etiológico de SRAG em mulheres entre a faixa 50-60 no bairro Nova Betânia?"
    )
    resp2 = cliente.post("/perguntar", json={"mensagem": q2, "historico": historico})

    assert resp2.status_code == 200
    res2 = resp2.json()
    assert res2["rota"] == "CLARIFICAR"
    assert res2["selo"] == "SEM_RESPOSTA"
    assert "27,27%" not in res2["resposta"]
    assert "COVID-19" not in res2["resposta"]
    assert "resultado_consulta" not in res2
