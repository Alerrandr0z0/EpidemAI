from types import SimpleNamespace

import pytest

from epidemai.composicao_nlu import compor_plano
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU


def resultado(texto, decisao="executar", confianca=1.0, depende=False):
    componentes = [dict(
        id="c1", trecho=dict(fonte="pergunta", inicio=0, fim=len(texto), texto=texto),
        decisao=decisao, depende_de=[],
    )]
    return SimpleNamespace(anotacao=AnotacaoNLU(
        versao="1.0.0", id="teste", familia_id="teste",
        entrada=dict(pergunta=texto, historico=[]),
        componentes=componentes, esclarecimento=None,
    ), confianca=confianca, seletiva={})


@pytest.mark.parametrize("decisao,confianca", [
    ("clarificar", 1.), ("fora_escopo", 1.), ("nao_respondível", 1.), ("executar", .2),
])
def test_sem_execucao(decisao, confianca):
    texto = "Quantos casos em 2022?"
    plano = compor_plano(texto, [], preditor=SimpleNamespace(
        predizer=lambda *args: resultado(texto, decisao, confianca)))
    assert plano.validas == []
    assert plano.invalidas


def test_uma_predicao():
    chamadas = []
    texto = "Quantos casos em 2022?"
    def predizer(pergunta, historico):
        chamadas.append((pergunta, historico))
        return resultado(texto)
    plano = compor_plano(texto, [], preditor=SimpleNamespace(predizer=predizer))
    assert len(chamadas) == 1
    assert len(plano.validas) == 1


@pytest.mark.parametrize("rota", ["/perguntar", "/perguntar-stream"])
def test_http_uma_inferencia_recusa_zero_sql(monkeypatch, rota):
    from fastapi.testclient import TestClient
    from epidemai import api, analitico
    chamadas = []
    texto = "Quantos casos em 2022?"
    def responder(pergunta, historico, confirmacao=None):
        chamadas.append((pergunta, historico))
        return {"selo": "SEM_RESPOSTA", "rota": "CLARIFICAR",
                "resposta": "Esclareça o pedido.", "fontes": [], "guard": {"aprovado": True}}
    monkeypatch.setattr(api, "obter_servico_consultas",
                        lambda: SimpleNamespace(responder=responder))
    def proibido(*args, **kwargs):
        raise AssertionError("SQL proibido")
    monkeypatch.setattr(api, "pipeline", proibido)
    monkeypatch.setattr(analitico, "_executar_spec", proibido)
    r = TestClient(api.criar_app()).post(rota, json={"mensagem": texto})
    assert r.status_code == 200
    assert len(chamadas) == 1
    if rota.endswith("stream"):
        assert '"tipo":"inicio"' in r.text or '"tipo": "inicio"' in r.text
        assert '"tipo":"fim"' in r.text or '"tipo": "fim"' in r.text
    else:
        assert r.json()["selo"] == "SEM_RESPOSTA"


def test_health_sem_modelo_e_falha_tecnica_503(monkeypatch):
    from fastapi.testclient import TestClient
    from epidemai import api
    def indisponivel():
        raise RuntimeError("offline")
    monkeypatch.setattr(api, "obter_servico_consultas", indisponivel)
    cliente = TestClient(api.criar_app())
    assert cliente.get("/health").status_code == 200
    for rota in ("/perguntar", "/perguntar-stream"):
        r = cliente.post(rota, json={"mensagem": "Quantos casos em 2022?"})
        assert r.status_code == 503
        assert r.json()["detail"] == "serviço de consultas indisponível"


def test_independente_e_dependente_parcial():
    texto = "Quantos casos em 2022? Quantos óbitos em 2023?"
    primeiro, segundo = texto.split("? ")
    primeiro += "?"
    anotacao = AnotacaoNLU(
        versao="1.0.0", id="t", familia_id="t",
        entrada=dict(pergunta=texto, historico=[]), esclarecimento=None,
        componentes=[
            dict(id="a", trecho=dict(fonte="pergunta", inicio=0, fim=len(primeiro), texto=primeiro),
                 decisao="executar", depende_de=[]),
            dict(id="b", trecho=dict(fonte="pergunta", inicio=len(primeiro)+1, fim=len(texto), texto=segundo),
                 decisao="executar", depende_de=["a"]),
        ])
    plano = compor_plano(texto, preditor=SimpleNamespace(predizer=lambda *args: SimpleNamespace(
        anotacao=anotacao, confianca=1., seletiva={})))
    assert len(plano.validas) == 1
    assert len(plano.invalidas) == 1
    assert "dependente" in plano.invalidas[0][1][0]


@pytest.mark.parametrize("sufixo", [" sem UTI", " em 2023", " em Natal"])
def test_span_nao_pode_omitir_restricao(sufixo):
    trecho = "Quantos casos em 2024"
    pergunta = trecho + sufixo
    res = resultado(trecho)
    anotacao = res.anotacao.model_copy(update={
        "entrada": res.anotacao.entrada.model_copy(update={"pergunta": pergunta})
    })
    plano = compor_plano(pergunta, preditor=SimpleNamespace(predizer=lambda *args:
        SimpleNamespace(anotacao=anotacao, confianca=1., seletiva={})))
    assert plano.validas == []
    assert plano.invalidas


@pytest.mark.parametrize("texto,aceita", [
    ("Quantos casos em 2022?", False),
    ("Quantos casos de SRAG em 2022?", True),
])
def test_escopo_contextual_nunca_vira_srag_default(texto, aceita):
    historico = [{"role": "user", "content": "O que é dengue?"}]
    res = resultado(texto)
    anotacao = res.anotacao.model_copy(update={"entrada":
        res.anotacao.entrada.model_copy(update={"historico": ["O que é dengue?"]})})
    plano = compor_plano(texto, historico, preditor=SimpleNamespace(
        predizer=lambda *args: SimpleNamespace(anotacao=anotacao, confianca=1., seletiva={})))
    assert bool(plano.validas) is aceita


def test_boundary_limita_quatro_componentes_mesmo_preditor_fake():
    texto = ";".join(["casos"] * 5)
    anotacao = AnotacaoNLU(
        versao="1.0.0", id="t", familia_id="t",
        entrada=dict(pergunta=texto, historico=[]), esclarecimento=None,
        componentes=[dict(id=str(i), trecho=dict(
            fonte="pergunta", inicio=i*6, fim=i*6+5, texto="casos"),
            decisao="executar", depende_de=[]) for i in range(5)])
    plano = compor_plano(texto, preditor=SimpleNamespace(predizer=lambda *args:
        SimpleNamespace(anotacao=anotacao, confianca=1., seletiva={})))
    assert plano.validas == []
    assert "quatro" in plano.invalidas[0][1][0]


def test_confirmacao_contextual_explicita_limpa_anos_sem_trocar_metrica():
    texto = "Em todos os anos não há nenhum caso??"
    anterior = "Taxa de letalidade dos homens com 22 anos em alto do sumare?"
    res = resultado(texto)
    anotacao = res.anotacao.model_copy(update={"entrada":
        res.anotacao.entrada.model_copy(update={"historico": [anterior]})})
    plano = compor_plano(texto, [{"role": "user", "content": anterior}], preditor=SimpleNamespace(
        predizer=lambda *args: SimpleNamespace(anotacao=anotacao, confianca=1., seletiva={})))
    assert len(plano.validas) == 1
    spec = plano.validas[0][1]
    assert spec.metrica.value == "letalidade_encerrados"
    assert spec.filtros.anos_epi == []
    assert spec.filtros.sexo == "M"
    assert spec.filtros.idade_anos == 22


@pytest.mark.parametrize("texto", [
    "Em todos os anos não há nenhum caso??",
    "Qual foi o principal agente etiológico?",
    "Qual a letalidade?",
])
def test_contexto_misto_nao_vira_consulta_global(texto):
    anterior = "Quantos casos de mulheres em 2022? E a vacinação?"
    res = resultado(texto)
    anotacao = res.anotacao.model_copy(update={"entrada":
        res.anotacao.entrada.model_copy(update={"historico": [anterior]})})
    plano = compor_plano(texto, [{"role": "user", "content": anterior}], preditor=SimpleNamespace(
        predizer=lambda *args: SimpleNamespace(anotacao=anotacao, confianca=1., seletiva={})))
    assert plano.validas == []
    assert plano.invalidas


def test_consulta_autonoma_explicita_apos_contexto_misto():
    texto = "Quantos casos de SRAG em Mossoró em 2024?"
    anterior = "Quantos casos de mulheres em 2022? E a vacinação?"
    res = resultado(texto)
    anotacao = res.anotacao.model_copy(update={"entrada":
        res.anotacao.entrada.model_copy(update={"historico": [anterior]})})
    plano = compor_plano(texto, [{"role": "user", "content": anterior}], preditor=SimpleNamespace(
        predizer=lambda *args: SimpleNamespace(anotacao=anotacao, confianca=1., seletiva={})))
    assert len(plano.validas) == 1
    assert plano.validas[0][1].filtros.anos_epi == [2024]
    assert plano.validas[0][1].filtros.sexo is None
