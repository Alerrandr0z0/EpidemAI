"""Testes unitários offline do Scope-Faithfulness Gate de produção (Etapa 2)."""

from __future__ import annotations

import json

import pytest

from epidemai.consultas.catalogo import Catalogo, Planejamento
from epidemai.consultas.contratos import SpanExtraido
from epidemai.consultas.escopo import avaliar_escopo_e_planejar, rotulos_para_operacao
from epidemai.consultas.orquestrador import ServicoConsultas


def _cat_srag() -> Catalogo:
    return Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "contagem_notificacoes",
                    "descricao": "Total de notificações de SRAG em um único ano epidemiológico.",
                    "recorte_publico": (
                        "Notificações de SRAG relacionadas a Mossoró; sem recortes por sexo, UTI ou óbito."
                    ),
                    "url": "http://127.0.0.1:9999/summary",
                    "parametros": {"ano": {"tipo": "inteiro", "nome_http": "years", "minimo": 2019, "maximo": 2025}},
                    "campo_resultado": "total",
                    "rotulo": "Notificações de SRAG",
                    "unidade": "notificações",
                    "fonte": "Painel SRAG",
                }
            ]
        }
    )


def test_catalogo_retrocompativel_e_digest_sensivel_a_novos_campos() -> None:
    cat_antigo = _cat_srag()
    bruto = cat_antigo.model_dump()
    bruto["operacoes"][0]["escopo_fixo_aceito"] = ["Mossoró", "SRAG"]
    cat_novo = Catalogo.model_validate_json(json.dumps(bruto))
    assert cat_novo.operacoes[0].escopo_fixo_aceito == ["Mossoró", "SRAG"]
    assert ServicoConsultas(cat_antigo, llm=None, planejador=object())._digest() != ServicoConsultas(  # type: ignore[arg-type]
        cat_novo, llm=None, planejador=object()  # type: ignore[arg-type]
    )._digest()


def test_planejamento_rejeita_consultar_com_restricoes_nao_mapeadas() -> None:
    with pytest.raises(ValueError):
        Planejamento(
            acao="consultar",
            operacao="contagem_notificacoes",
            argumentos={"ano": 2024},
            esclarecimento=None,
            restricoes_nao_mapeadas=["mulheres"],
        )


def test_escopo_bloqueia_filtros_negacoes_variaveis_e_aceita_escopo_fixo() -> None:
    cat = _cat_srag()
    op = cat.operacoes[0]
    _, mapa = rotulos_para_operacao(op)
    rot_ano = next(iter(mapa))

    p_ok = "Quantas notificações de SRAG em Mossoró em 2024?"
    pl_ok = avaliar_escopo_e_planejar(
        p_ok,
        cat,
        op,
        [SpanExtraido("2024", rot_ano, p_ok.index("2024"), p_ok.index("2024") + 4, 0.9)],
        [SpanExtraido("Mossoró", "localidade", p_ok.index("Mossoró"), p_ok.index("Mossoró") + 7, 0.9)],
        mapa,
    )
    assert pl_ok.acao == "consultar"
    assert pl_ok.argumentos == {"ano": 2024}

    for p_bad in (
        "Quantas notificações de SRAG sem internação em UTI em 2024?",
        "Quero notificações de 2023 fora do município de Mossoró.",
        "Qual a taxa de letalidade de SRAG em 2024?",
        "Compare notificações entre 2023 e 2024.",
        "Qual foi o gasto particular em farmácias comerciais em 2024?",
        "Qual foi o trajeto horário por GPS dos contatos em 2024?",
    ):
        pl_bad = avaliar_escopo_e_planejar(p_bad, cat, op, [], [], mapa)
        assert pl_bad.acao == "nao_suportado", p_bad

    pl_empty = avaliar_escopo_e_planejar("Quantas notificações em 2024?", Catalogo(operacoes=[]), None, [], [], {})
    assert pl_empty.acao == "nao_suportado"
    assert "catalog_empty" in pl_empty.restricoes_nao_mapeadas


def test_escopo_aceita_metricas_suportadas_mesmo_apos_sem_recortes() -> None:
    cat = Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "letalidade_acumulada",
                    "descricao": "Taxa de letalidade acumulada de SRAG em Mossoró.",
                    "recorte_publico": "Letalidade acumulada em Mossoró; sem recortes por sexo ou bairro.",
                    "url": "http://127.0.0.1:9999/summary",
                    "parametros": {},
                    "campo_resultado": "death_rate",
                    "tipo_resultado": "numero",
                    "rotulo": "Letalidade acumulada",
                    "unidade": "%",
                    "fonte": "SRAGBack",
                    "metricas_suportadas": ["letalidade"],
                    "escopo_fixo_aceito": ["letalidade", "acumulada", "SRAG", "Mossoró"],
                }
            ]
        }
    )
    op = cat.operacoes[0]
    q = "Qual é a letalidade acumulada de SRAG em Mossoró?"
    pl = avaliar_escopo_e_planejar(
        q,
        cat,
        op,
        [],
        [SpanExtraido("letalidade acumulada", "metrica_ou_comparacao", q.index("letalidade"), q.index("acumulada") + 9, 0.9)],
        {},
    )
    assert pl.acao == "consultar"
    assert pl.operacao == "letalidade_acumulada"
    assert pl.argumentos == {}
