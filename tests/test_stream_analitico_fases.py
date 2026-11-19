"""Contrato de fases SSE, sem relógio, modelos ou serviços externos."""
import datetime as dt
import sqlite3
from types import SimpleNamespace

import pytest

from epidemai import analitico
from epidemai.intencao import medida_de
from epidemai.query_spec import QuerySpec
from epidemai.roteador import RotaIntencao
from epidemai.vocabulario import MetricaID


@pytest.fixture
def preparar(tmp_path, monkeypatch):
    banco = tmp_path / "srag.db"
    hoje = dt.date.today().isoformat()
    with sqlite3.connect(banco) as conn:
        conn.execute(
            "CREATE TABLE casos_srag (DT_NOTIFIC TEXT, DT_SIN_PRI TEXT, "
            "BAIRRO_REF TEXT, ZONA TEXT, EVOLUCAO INTEGER, CS_SEXO TEXT)"
        )
        conn.executemany(
            "INSERT INTO casos_srag VALUES (?, ?, 'CENTRO', 'Urbana', 1, 'M')",
            [(hoje, hoje)] * 5,
        )
    contagem = QuerySpec(medida=medida_de(MetricaID.CASOS_NOTIFICADOS))
    razao = QuerySpec(medida=medida_de(MetricaID.LETALIDADE_ENCERRADOS))
    vazia = QuerySpec.model_validate({
        **razao.model_dump(),
        "filtros": [{"campo": "sexo", "operador": "=", "valor": "F"}],
    })

    def configurar(caso="dado", cliente=None, multipla=False):
        spec = {"dado": contagem, "parcial": razao, "sem_resposta": vazia}.get(caso, contagem)
        validas = [("consulta", spec)] * (2 if multipla else 1)
        invalidas = []
        if caso == "recusa":
            validas, invalidas = [], [("vacinação", ["vacinação"])]
        monkeypatch.setattr(analitico, "_resolver_sentencas", lambda *a, **kw: (validas, invalidas))
        return dict(
            db_path=banco, cliente_llm=cliente,
            plano=SimpleNamespace(decisao=SimpleNamespace(rota=RotaIntencao.DADOS)),
        )
    return configurar


@pytest.mark.parametrize("fechar_em", ["inicio", "cartao"])
def test_fechar_antes_da_sintese_nao_chama_llm(preparar, fechar_em):
    chamadas = []

    class Barreira:
        def chat(self, *args, **kwargs):
            chamadas.append("llm")
            raise AssertionError("Síntese não autorizada antes de consumir o cartão")

    kwargs = preparar(cliente=Barreira())
    # Observe o cartão real, sem depender da forma textual do fallback.
    cartoes = []
    original = analitico.formatar_cartao_analitico
    from unittest.mock import patch
    def observar(*args, **kw):
        texto = original(*args, **kw)
        cartoes.append(texto)
        return texto
    with patch.object(analitico, "formatar_cartao_analitico", observar):
        stream = analitico.responder_analitico_stream("consulta", **kwargs)
        assert next(stream)["tipo"] == "inicio"
        assert chamadas == []
        if fechar_em == "cartao":
            texto = ""
            while texto != cartoes[0]:
                evento = next(stream)
                assert evento["tipo"] == "delta"
                texto += evento["texto"]
                assert chamadas == []
        stream.close()
    assert chamadas == []


@pytest.mark.parametrize("multipla", [False, True])
def test_todos_cartoes_emitidos_antes_de_sintetizar(preparar, monkeypatch, multipla):
    kwargs = preparar(multipla=multipla)
    emitido = []
    chamadas = []
    original = analitico._sintetizar_analitico

    def barreira(pergunta, info, cliente_llm=None):
        assert emitido[0]["tipo"] == "inicio"
        assert "".join(e["texto"] for e in emitido[1:]) == info["texto_cartao"]
        assert len(info["cartoes"]) == (2 if multipla else 1)
        chamadas.append("sintese")
        return original(pergunta, info, cliente_llm=cliente_llm)

    monkeypatch.setattr(analitico, "_sintetizar_analitico", barreira)
    for evento in analitico.responder_analitico_stream("consulta", **kwargs):
        emitido.append(evento)
    assert chamadas == ["sintese"]
    assert emitido[-1]["tipo"] == "fim"


@pytest.mark.parametrize("caso", ["dado", "sem_resposta", "parcial", "indisponivel", "guard", "recusa"])
def test_paridade_json_fim_e_deltas(preparar, caso):
    chamadas = []

    class Cliente:
        def chat(self, *args, **kwargs):
            chamadas.append("llm")
            if caso == "indisponivel":
                raise RuntimeError("offline")
            return "Foram registrados 987654321 casos."

    cliente = Cliente() if caso in ("indisponivel", "guard") else None
    kwargs = preparar(caso, cliente)
    json = analitico.processar_requisicao_analitica("consulta", **kwargs)
    eventos = list(analitico.responder_analitico_stream("consulta", **kwargs))
    assert eventos[0]["fontes"] == json["fontes"]
    fim = eventos[-1]
    assert fim["tipo"] == "fim"
    for campo in ("resposta", "selo", "guard"):
        assert fim[campo] == json[campo]
    assert "".join(e["texto"] for e in eventos if e["tipo"] == "delta") == json["resposta"]
    if cliente:
        assert chamadas == ["llm", "llm"]
        assert "987654321" not in json["resposta"]
