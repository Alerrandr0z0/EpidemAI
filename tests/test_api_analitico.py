"""
TESTES DE INTEGRAÇÃO DO AGENTE ANALÍTICO NA API (FATIA 2, FASE 1)
=================================================================
Verifica se as rotas /perguntar e /perguntar-stream interceptam e respondem
consultas quantitativas de SRAG com selo DADO, recusam perguntas fora de escopo
e mantêm consultas clínicas no RAG documental.
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from epidemai.api import app
from epidemai.analitico import processar_requisicao_analitica, responder_analitico_stream

from epidemai.config import settings

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = settings.srag_db

pytestmark = pytest.mark.usefixtures("nlu_componentes_independentes")


class DublePipeline:
    indice_ok = True
    erro_indice = ""

    def responder(self, pergunta, historico=None, midia=None):
        return {
            "resposta": "Definição documental de SRAG segundo o Guia.",
            "selo": "DOCUMENTAL",
            "fontes": [{"n": 1, "citacao": "Guia MS 2023", "pagina": 10}],
            "guard": {"aprovado": True},
            "recuperacao": {"n_hits": 1, "chunks": []},
        }

    def responder_stream(self, pergunta, historico=None, midia=None):
        yield {"tipo": "inicio", "n_hits": 1, "contexto_chars": 100, "fontes": [{"n": 1, "citacao": "Guia MS 2023"}]}
        yield {"tipo": "delta", "texto": "Definição documental de SRAG."}
        yield {"tipo": "fim", "resposta": "Definição documental de SRAG.", "selo": "DOCUMENTAL", "guard": {"aprovado": True}}


@pytest.fixture
def cliente(monkeypatch):
    import epidemai.api as api
    monkeypatch.setattr(api, "pipeline", lambda: DublePipeline())
    client = TestClient(app)
    yield client
    app.dependency_overrides.clear()


@pytest.fixture
def client(cliente):
    return cliente


@pytest.mark.parametrize("rota", ["/perguntar", "/perguntar-stream"])
def test_indice_indisponivel_nao_bloqueia_consulta_analitica(monkeypatch, rota):
    import epidemai.api as api

    class SemIndice(DublePipeline):
        indice_ok = False
        erro_indice = "indisponível"

    monkeypatch.setattr(api, "pipeline", lambda: SemIndice())
    client = TestClient(app)
    resp = client.post(rota, json={"mensagem": "Quantos casos de SRAG em Mossoró?"})
    assert resp.status_code == 200
    resp = client.post(rota, json={"mensagem": "O que é influenza?"})
    assert resp.status_code == 503


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_perguntar_letalidade_acumulada_retorna_dado(cliente):
    """'Qual é letalidade acumulada atual?' deve emitir cartão com 29,15% e selo DADO_PARCIAL."""
    resp = cliente.post("/perguntar", json={"mensagem": "Qual é letalidade acumulada atual?"})
    assert resp.status_code == 200
    dados = resp.json()
    assert "DADO" in dados["selo"]
    assert "29,15%" in dados["resposta"]
    assert "688" in dados["resposta"]
    assert "2.360" in dados["resposta"]
    assert len(dados["fontes"]) == 1
    assert "SIVEP-Gripe" in dados["fontes"][0]["citacao"]


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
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
    assert "DADO" in fim["selo"]
    assert "29,15%" in fim["resposta"]


def test_recusa_escopo_dengue_na_2a(cliente):
    """Consulta quantitativa de dengue deve ser recusada com motivo explícito."""
    resp = cliente.post("/perguntar", json={"mensagem": "Quantos casos de dengue em Mossoró em 2024?"})
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["selo"] == "SEM_RESPOSTA"
    assert "SRAG" in dados["resposta"]
    assert "DENGUE" in dados["resposta"]


def test_recusa_escopo_brasil_na_2a(cliente):
    """Consulta quantitativa sobre o Brasil deve ser recusada para a base municipal 2A."""
    resp = cliente.post("/perguntar", json={"mensagem": "Quantos casos de SRAG no Brasil em 2024?"})
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["selo"] == "SEM_RESPOSTA"
    assert "Mossoró/RN" in dados["resposta"]
    assert "BRASIL" in dados["resposta"]


def test_pergunta_clinica_vai_para_rag_documental(cliente):
    """Pergunta puramente conceitual ou de conduta continua indo para o RAG documental."""
    resp = cliente.post("/perguntar", json={"mensagem": "Qual a definição de Síndrome Respiratória Aguda Grave?"})
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["selo"] == "DOCUMENTAL"
    assert "Definição documental" in dados["resposta"]


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_homens_22_anos_alto_do_sumare_nao_emite_taxa_global(cliente):
    """Pergunta sobre homens de 22 anos no Alto do Sumaré deve reportar 0 casos, NUNCA 21,37%."""
    resp = cliente.post("/perguntar", json={"mensagem": "Taxa de letalidade dos homens com 22 anos em alto do sumare"})
    assert resp.status_code == 200
    dados = resp.json()
    assert "21,37%" not in dados["resposta"]
    assert "0" in dados["resposta"]
    assert "Nenhum caso" in dados["resposta"]


def test_filtro_nao_suportado_recusa_explicitamente(cliente):
    """Filtro de comorbidade não disponível deve falhar fechado com aviso educativo."""
    resp = cliente.post("/perguntar", json={"mensagem": "Letalidade de homens diabéticos com 22 anos em alto do sumare"})
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["selo"] == "SEM_RESPOSTA"
    assert "diabéticos" in dados["resposta"] or "diabeticos" in dados["resposta"]


def test_resolver_consulta_analitica_com_idade_e_bairro():
    from epidemai.analitico import resolver_consulta_analitica
    consulta, sobras, motivo = resolver_consulta_analitica("Taxa de letalidade dos homens com 22 anos em alto do sumare")
    assert consulta is not None
    assert sobras == []
    assert motivo is None
    assert any(c.campo == "bairro" and c.valor == ["ALTO DO SUMARE"] for c in consulta.filtros)
    assert any(c.campo == "sexo" and c.valor == "M" for c in consulta.filtros)
    assert consulta.idade is not None and consulta.idade.valor == 22


def test_resolver_consulta_analitica_com_sobras():
    from epidemai.analitico import resolver_consulta_analitica
    consulta, dominios, motivo = resolver_consulta_analitica("Taxa de letalidade de homens cardiopatas em mossoro")
    assert "comorbidade" in dominios
    assert motivo == "criterios_nao_atendidos"



@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_cartao_analitico_declara_filtros_aplicados(cliente):
    """O cartão analítico deve explicitar todos os filtros aplicados no cabeçalho."""
    resp = cliente.post("/perguntar", json={"mensagem": "Taxa de letalidade dos homens com 22 anos em alto do sumare"})
    assert resp.status_code == 200
    dados = resp.json()
    resp_text = dados["resposta"]
    assert "Bairro: ALTO DO SUMARE" in resp_text or "Bairro: ALTO DO SUMARÉ" in resp_text
    assert "Sexo: Masculino" in resp_text
    assert "Idade: 22 anos" in resp_text


def test_todas_as_30_perguntas_ouro_passam_pelo_residual_check():
    """Das 30 referências, 25 são suportadas e cinco exigem clarificação explícita."""
    from epidemai.analitico import resolver_consulta_analitica

    ouro_path = BASE_DIR / "data" / "perguntas_ouro_dados.json"
    with open(ouro_path, "r", encoding="utf-8") as f:
        perguntas = json.load(f)

    nao_implementadas = {
        11: "termos_nao_resolvidos",  # distribuição anual em intervalo
        12: "termos_nao_resolvidos",  # óbitos anuais em intervalo
        17: "termos_nao_resolvidos",  # ano do maior pico
        18: "termos_nao_resolvidos",  # óbitos confirmados por etiologia
        19: "termos_nao_resolvidos",  # mês de maior frequência
    }
    assert len(perguntas) == 30
    assert {p["id"] for p in perguntas} == set(range(1, 31))
    falhas = []
    suportadas = []
    for p in perguntas:
        texto = p["pergunta"]
        consulta, sobras, motivo = resolver_consulta_analitica(texto)
        if p["id"] in nao_implementadas:
            assert consulta is None, (p["id"], texto, consulta)
            assert motivo == nao_implementadas[p["id"]], (p["id"], motivo)
            continue
        suportadas.append(p["id"])
        if sobras or consulta is None:
            falhas.append((p["id"], texto, sobras, motivo))

    assert not falhas, f"Perguntas-ouro rejeitadas pelo residual check: {falhas}"
    assert len(suportadas) == 25


@pytest.mark.parametrize("id_pergunta", [11, 12, 17, 18, 19])
def test_ouro_operacao_nao_representada_nao_executa_sql(id_pergunta, monkeypatch):
    import epidemai.analitico as analitico

    perguntas = json.loads((BASE_DIR / "data" / "perguntas_ouro_dados.json").read_text())
    pergunta = next(p["pergunta"] for p in perguntas if p["id"] == id_pergunta)
    execucoes = []
    monkeypatch.setattr(analitico, "_executar_spec", lambda *a, **kw: execucoes.append(a))
    spec, _, motivo = analitico.resolver_consulta_analitica(pergunta)
    assert spec is None
    assert motivo == "termos_nao_resolvidos"
    resultado = processar_requisicao_analitica(pergunta)
    assert resultado["selo"] == "SEM_RESPOSTA"
    assert resultado["rota"] == "CLARIFICAR"
    assert not execucoes


def test_negacao_ambigua_nao_executa_nem_cai_no_rag(cliente, monkeypatch):
    import epidemai.analitico as analitico

    pergunta = "Em todos os casos, não nenhum homem com 22 anos em alto do sumare???"
    execucoes = []
    monkeypatch.setattr(analitico, "_executar_spec", lambda *a, **kw: execucoes.append(a))
    spec, sobras, motivo = analitico.resolver_consulta_analitica(pergunta)
    assert spec is None
    assert sobras and motivo == "termos_nao_resolvidos"
    resposta = cliente.post("/perguntar", json={"mensagem": pergunta})
    assert resposta.status_code == 200
    dados = resposta.json()
    assert dados["selo"] == "SEM_RESPOSTA"
    assert dados["rota"] == "CLARIFICAR"
    assert "Definição documental" not in dados["resposta"]
    assert "a consulta não foi executada" in dados["resposta"]
    assert "criterios_nao_atendidos" in dados["motivo"]
    assert not execucoes


def test_followup_apos_turno_misto_nao_herda_coorte_nem_executa_sql(cliente, monkeypatch):
    import epidemai.analitico as analitico

    historico = [
        {"role": "user", "content": "Qual a letalidade de SRAG em mulheres na Nova Betânia? E a vacinação?"},
        {"role": "assistant", "content": "A vacinação não está disponível no catálogo."},
    ]
    execucoes = []
    monkeypatch.setattr(analitico, "_executar_spec", lambda *a, **kw: execucoes.append(a))
    resposta = cliente.post("/perguntar", json={
        "mensagem": "Qual foi o principal agente etiológico?", "historico": historico,
    })
    assert resposta.status_code == 200
    dados = resposta.json()
    assert dados["selo"] == "SEM_RESPOSTA"
    assert dados["rota"] == "CLARIFICAR"
    assert "Definição documental" not in dados["resposta"]
    assert not execucoes


def test_cartao_suprimido_em_contagem_nao_mostra_obitos():
    """Se a métrica é contagem pura de casos e não há registros, não exibe 'óbitos: 0'."""
    from epidemai.analitico import formatar_cartao_analitico

    fake_resultado = {
        "selo": "SEM_RESPOSTA",
        "metrica": {"rotulo": "Casos Notificados", "tipo": "contagem", "unidade": "casos"},
        "valor": None,
        "motivo": "supressao_territorial",
        "metadados": {},
        "avisos": [],
        "consulta": {"filtros": {"bairros": ["ALTO DO SUMARE"]}},
    }
    card = formatar_cartao_analitico(fake_resultado)
    assert "Óbitos apurados" not in card
    assert "Casos encerrados" not in card
    assert "Nenhum caso" in card


def test_glue_words_nao_existe_mais_no_analitico():
    import epidemai.analitico as mod_analitico
    assert not hasattr(mod_analitico, "GLUE_WORDS"), "GLUE_WORDS deve ser completamente aposentado"


def test_pergunta_coloquial_morreram_retorna_obitos():
    from epidemai.analitico import resolver_consulta_analitica
    from epidemai.intencao import medida_de
    from epidemai.vocabulario import MetricaID
    c, sobras, motivo = resolver_consulta_analitica("quantos morreram de srag em 2023")
    assert c is not None
    assert c.medida == medida_de(MetricaID.OBITOS_TOTAIS)
    assert any(cnd.campo == "ano_epi" and cnd.valor == [2023] for cnd in c.filtros)
    assert not sobras


def test_homem_singular_extrai_sexo_masculino():
    """Garante que 'homem' no singular é extraído como sexo Masculino (M)."""
    from epidemai.analitico import resolver_consulta_analitica
    from epidemai.intencao import medida_de
    from epidemai.vocabulario import MetricaID
    c, sobras, motivo = resolver_consulta_analitica("Quantos casos de homem com 22 anos em alto do sumare?")
    assert c is not None
    assert any(cnd.campo == "sexo" and cnd.valor == "M" for cnd in c.filtros)
    assert c.idade is not None and c.idade.valor == 22
    assert any(cnd.campo == "bairro" and cnd.valor == ["ALTO DO SUMARE"] for cnd in c.filtros)
    assert c.medida == medida_de(MetricaID.CASOS_NOTIFICADOS)


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_pergunta_todos_os_casos_homem_22_anos_alto_do_sumare_nao_cai_no_rag(cliente):
    """Recorte inequívoco de homem/idade/bairro retorna contagem, nunca RAG documental."""
    resp = cliente.post("/perguntar", json={"mensagem": "Quantos casos de homem com 22 anos em alto do sumare?"})
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["selo"] in ("DADO", "DADO_PARCIAL", "SEM_RESPOSTA")
    assert "Definição documental" not in dados["resposta"]
    assert "Casos notificados" in dados["resposta"] or "casos" in dados["resposta"].lower()
    assert "0" in dados["resposta"]
    assert "ALTO DO SUMARE" in dados["resposta"]


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_ordem_resposta_cartao_antes_da_sintese(cliente):
    """I3: /perguntar deve compor a resposta na mesma ordem do stream:
    cartão determinístico primeiro, síntese explicativa no final."""
    resp = cliente.post("/perguntar", json={"mensagem": "Taxa de letalidade dos homens com 22 anos em alto do sumare"})
    assert resp.status_code == 200
    dados = resp.json()
    assert dados["resposta"].lstrip().startswith("### Vigilância Epidemiológica"), (
        "Cartão determinístico deve vir antes da síntese (paridade com o stream)"
    )
    sintese = dados["resposta"].rsplit("\n\n", 1)[-1]
    assert sintese.strip() and "###" not in sintese, "Síntese deve ser o parágrafo final da resposta"


def test_perguntar_analitico_erro_registra_telemetria_e_502(monkeypatch):
    """I4: exceção no caminho analítico do /perguntar deve virar 502 com telemetria
    registrada (concluiu=False), espelhando o tratamento do stream."""
    from epidemai import api as api_mod

    monkeypatch.setattr(api_mod, "pipeline", lambda: DublePipeline())
    eventos: list[dict] = []

    class TlmDuble:
        def registrar(self, **kw):
            eventos.append(kw)

    tlm_original = api_mod.telemetria
    proc_original = api_mod.processar_requisicao_analitica

    def explode(*args, **kwargs):
        raise RuntimeError("falha simulada")

    api_mod.telemetria = TlmDuble()
    api_mod.processar_requisicao_analitica = explode
    try:
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.post("/perguntar", json={"mensagem": "Quantos casos de SRAG em Mossoró em 2024?"})
        assert resp.status_code == 502
        assert eventos, "Telemetria deve registrar a falha do caminho analítico"
        assert eventos[-1].get("concluiu") is False
    finally:
        api_mod.telemetria = tlm_original
        api_mod.processar_requisicao_analitica = proc_original
        app.dependency_overrides.clear()


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_continuidade_com_historico_e_sintese():
    historico = [
        {"role": "user", "content": "Taxa de letalidade dos homens com 22 anos em alto do sumare?"},
        {"role": "assistant", "content": "### 📊 Vigilância Epidemiológica de SRAG\n*Bairro: ALTO DO SUMARE · Sexo: Masculino · Idade: 22 anos*..."},
    ]
    pergunta = "E quantos casos?"

    # Processar requisição analítica com histórico
    res = processar_requisicao_analitica(pergunta, historico=historico)

    assert res["selo"] in ("DADO", "DADO_PARCIAL")
    assert "ALTO DO SUMARE" in res["resposta"]
    assert "22 anos" in res["resposta"] or "22" in res["resposta"]
    # Com cartão primeiro, a síntese é o último parágrafo; ela não deve citar o total municipal
    sintese = res["resposta"].rsplit("\n\n", 1)[-1]
    assert "2.445" not in sintese
    assert res["guard"]["aprovado"] is True


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_sintese_com_cliente_llm_e_rejeicao_de_alucinacao():
    class FakeLlmConforme:
        def chat(self, mensagens, max_tokens=150):
            return "No Alto do Sumaré não há registros para homens de 22 anos entre 2021 e 2025."

    class FakeLlmAlucinador:
        def chat(self, mensagens, max_tokens=150):
            return "Foram encontrados 99 casos para essa faixa etária no bairro em 2023."

    historico = [
        {"role": "user", "content": "Taxa de letalidade dos homens com 22 anos em alto do sumare?"},
        {"role": "assistant", "content": "### 📊 Vigilância Epidemiológica de SRAG\n*Bairro: ALTO DO SUMARE · Sexo: Masculino · Idade: 22 anos*..."},
    ]
    pergunta = "E quantos casos?"

    # 1. LLM com resposta factual autorizada
    res_ok = processar_requisicao_analitica(pergunta, historico=historico, cliente_llm=FakeLlmConforme())
    assert res_ok["guard"]["aprovado"] is True
    assert "No Alto do Sumaré não há registros" in res_ok["resposta"]

    # 2. LLM alucinador deve ser reprovado pelo guard e descartado em favor do fallback determinístico
    res_fallback = processar_requisicao_analitica(pergunta, historico=historico, cliente_llm=FakeLlmAlucinador())
    assert res_fallback["guard"]["aprovado"] is True
    assert "99" not in res_fallback["resposta"]
    assert "Confirmando os registros da série histórica" in res_fallback["resposta"]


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
    assert "ALTO DO SUMARE" in conteudo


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
    assert dados["selo"] in ("DADO", "DADO_PARCIAL")
    assert "ALTO DO SUMARE" in dados["resposta"]
    assert "22 anos" in dados["resposta"] or "22" in dados["resposta"]


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_transcript_turno_misto_e_followup_etiologico():
    """Após turno misto, responde etiologia quando a coorte é reafirmada explicitamente."""
    q1 = "Qual a letalidade de SRAG em mulheres na Nova Betânia? E a vacinação?"
    res1 = processar_requisicao_analitica(q1)
    assert res1["rota"] == "DADOS"

    historico = [
        {"role": "user", "content": q1},
        {"role": "assistant", "content": res1["resposta"]},
    ]
    res2 = processar_requisicao_analitica(
        "Qual foi o principal agente etiológico de SRAG em mulheres na Nova Betânia?",
        historico=historico,
    )

    assert res2["rota"] == "DADOS"
    assert res2["selo"] in ("DADO", "DADO_PARCIAL")
    assert "COVID-19" in res2["resposta"]
    assert "NOVA BETANIA" in res2["resposta"]
    assert "meningite" not in res2["resposta"].lower()
    assert res2["guard"]["aprovado"] is True

    sintese = res2["resposta"].rsplit("\n\n", 1)[-1]
    assert "2.445" not in sintese
    assert "total de Mossoró" not in sintese


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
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
    assert dados["rota"] == "DADOS"
    assert "COVID-19" in dados["resposta"]
    assert "NOVA BETANIA" in dados["resposta"]
    assert "meningite" not in dados["resposta"].lower()


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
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
    assert "COVID-19" in conteudo
    assert "meningite" not in conteudo.lower()


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco srag_mossoro.db não encontrado no path local")
def test_dialogo_completo_faixa_etaria_e_duplo_followup(cliente):
    """Após turno misto, ambas as perguntas reafirmam explicitamente a coorte.

    Garante a faixa 50-60, a letalidade e a etiologia sem herança ambígua.
    """
    q1 = "Quais são taxa de letalidade entre a faixa 50-60 mulheres no bairro nova betânia? E qual percentagem dos vacinados dessa amostra?"
    res1 = cliente.post("/perguntar", json={"mensagem": q1}).json()

    assert res1["rota"] == "DADOS"
    assert res1["selo"] in ("DADO", "DADO_PARCIAL")
    assert "50 a 60 anos" in res1["resposta"]
    assert "NOVA BETANIA" in res1["resposta"]
    assert "27,27%" in res1["resposta"]
    assert "vacina" in res1["resposta"].lower()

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
    assert res2["rota"] == "DADOS"
    assert res2["selo"] in ("DADO", "DADO_PARCIAL")
    assert "27,27%" in res2["resposta"]
    assert "COVID-19" in res2["resposta"]
    assert "50 a 60 anos" in res2["resposta"]


def test_resolvedor_retorna_queryspec():
    from epidemai.analitico import resolver_consulta_analitica
    from epidemai.query_spec import QuerySpec

    spec, sobras, erro = resolver_consulta_analitica(
        "quantos casos de SRAG em mulheres no Centro em 2023?"
    )
    assert erro is None and not sobras
    assert isinstance(spec, QuerySpec)
    assert spec.medida.tipo == "contagem"
    assert any(c.campo == "sexo" and c.valor == "F" for c in spec.filtros)
    assert any(c.campo == "bairro" and c.valor == ["CENTRO"] for c in spec.filtros)


def test_executar_spec_devolve_envelope_canonico():
    from epidemai.analitico import _executar_spec
    from epidemai.intencao import medida_de
    from epidemai.query_spec import QuerySpec
    from epidemai.vocabulario import MetricaID

    spec = QuerySpec(medida=medida_de(MetricaID.CASOS_NOTIFICADOS))
    res = _executar_spec(spec, settings.srag_db)
    assert res["metrica"]["id"] == "casos_notificados"
    assert res["metrica"]["rotulo"] == "Casos notificados"
    assert "catalogo_versao" in res["metadados"]
    assert res["consulta"]["medida"]["tipo"] == "contagem"
    assert res["contrato_versao"] == "1.0.0"
    for chave in [
        "selo",
        "contrato_versao",
        "consulta",
        "metrica",
        "valor",
        "numerador",
        "denominador",
        "serie",
        "motivo",
        "metadados",
        "avisos",
        "cobertura",
    ]:
        assert chave in res


def test_nucleo_comum_alimenta_json_e_stream():
    pergunta = "quantos casos em 2023?"
    res = processar_requisicao_analitica(pergunta)
    eventos = list(responder_analitico_stream(pergunta))
    assert eventos[0]["tipo"] == "inicio"
    assert eventos[-1]["tipo"] == "fim"
    assert eventos[-1]["resposta"] == res["resposta"]
    assert eventos[-1]["selo"] == res["selo"]


def test_executar_analitico_interno_chaves_decisao():
    from epidemai.analitico import _executar_analitico_interno

    pergunta = "quantos casos em 2023?"
    res = _executar_analitico_interno(pergunta)
    for chave in [
        "selo",
        "resposta",
        "cartoes",
        "packs",
        "rota",
        "motivo",
        "resultados",
        "fontes",
    ]:
        assert chave in res
