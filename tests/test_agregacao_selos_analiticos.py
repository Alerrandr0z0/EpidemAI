"""Redução de selos com executor SQLite real, sem modelos ou serviços externos."""
from itertools import product
import sqlite3
from types import SimpleNamespace
import datetime as dt

import pytest

from epidemai import analitico
from epidemai.intencao import medida_de
from epidemai.query_spec import QuerySpec
from epidemai.roteador import RotaIntencao
from epidemai.vocabulario import MetricaID


SELOS = ("DADO", "DADO_PARCIAL", "SEM_RESPOSTA")
CASOS = [
    (selos, invalidas, esperado)
    for n in (1, 2)
    for selos in product(SELOS, repeat=n)
    for invalidas in (False, True)
    for esperado in (
        "SEM_RESPOSTA" if all(s == "SEM_RESPOSTA" for s in selos)
        else "DADO" if not invalidas and all(s == "DADO" for s in selos)
        else "DADO_PARCIAL",
    )
]


class SemLLM:
    def chat(self, *args, **kwargs):
        raise RuntimeError("Teste usa a síntese determinística, sem rede")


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
        "medida": razao.medida.model_dump(),
        "filtros": [{"campo": "sexo", "operador": "=", "valor": "F"}],
    })
    specs = dict(zip(SELOS, (contagem, razao, vazia)))
    plano = SimpleNamespace(decisao=SimpleNamespace(rota=RotaIntencao.DADOS))

    def configurar(selos, invalidas):
        validas = [("consulta", specs[s]) for s in selos]
        rejeitadas = [("vacinação", ["vacinação"])] if invalidas else []
        monkeypatch.setattr(
            analitico, "_resolver_sentencas", lambda *a, **kw: (validas, rejeitadas)
        )
        return dict(db_path=banco, plano=plano, cliente_llm=SemLLM())

    return configurar


@pytest.mark.parametrize("selos,invalidas,esperado", CASOS)
def test_reducao_no_nucleo(preparar, selos, invalidas, esperado):
    resultado = analitico._executar_analitico_interno(
        "consultas", **preparar(selos, invalidas)
    )
    assert [r["selo"] for r in resultado["resultados"]] == list(selos)
    assert resultado["selo"] == esperado
    assert resultado["rota"] == "DADOS"
    assert len(resultado["cartoes"]) == len(selos)
    assert len(resultado["packs"]) == len(selos)
    for res in resultado["resultados"]:
        if res["selo"] == "SEM_RESPOSTA":
            assert res["denominador"]["valor"] == 0
            assert res["valor"] is None


@pytest.mark.parametrize("selos,invalidas,esperado", CASOS)
def test_paridade_json_e_sse_final(preparar, selos, invalidas, esperado):
    kwargs = preparar(selos, invalidas)
    resposta = analitico.processar_requisicao_analitica("consultas", **kwargs)
    eventos = list(analitico.responder_analitico_stream("consultas", **kwargs))
    assert resposta["rota"] == "DADOS"
    assert eventos[0]["tipo"] == "inicio"
    assert eventos[0]["n_hits"] == len(selos)
    assert eventos[-1]["tipo"] == "fim"
    assert resposta["selo"] == eventos[-1]["selo"] == esperado
    assert resposta["resposta"] == eventos[-1]["resposta"]
    assert resposta["guard"] == eventos[-1]["guard"]
    assert "".join(e["texto"] for e in eventos if e["tipo"] == "delta") == resposta["resposta"]
