"""Testes unitários offline do Scope-Faithfulness Gate de produção (Etapa 2)."""

from __future__ import annotations

import json

import pytest

from epidemai.consultas.catalogo import Catalogo, Planejamento
from epidemai.consultas.contratos import SpanExtraido
from epidemai.consultas.escopo import (
    avaliar_escopo_e_planejar,
    detectar_restricao_fora_catalogo,
    rotulos_para_operacao,
)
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


def _cat_srag_filtros() -> Catalogo:
    return Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "total_notificacoes",
                    "descricao": "Total de notificações de SRAG em Mossoró.",
                    "recorte_publico": "Notificações de SRAG relacionadas a Mossoró; sem sexo ou faixa etária.",
                    "url": "http://127.0.0.1:9999/summary",
                    "parametros": {
                        "ano": {"tipo": "inteiro", "nome_http": "years", "minimo": 2019, "maximo": 2030, "obrigatorio": False},
                        "bairro": {
                            "tipo": "texto",
                            "nome_http": "bairros",
                            "enum": ["CENTRO", "ABOLICOES", "ALTO DE SAO MANOEL"],
                            "obrigatorio": False,
                        },
                        "agente": {
                            "tipo": "texto",
                            "nome_http": "agents",
                            "enum": ["COVID-19", "Influenza", "VSR"],
                            "aliases": {"COVID-19": ["covid", "coronavirus"]},
                            "obrigatorio": False,
                        },
                        "gravidade": {
                            "tipo": "texto",
                            "nome_http": "gravidade",
                            "enum": ["uti", "internacao", "ventilacao"],
                            "aliases": {
                                "uti": ["em uti", "internados em uti", "terapia intensiva"],
                                "internacao": ["internados", "hospitalizados"],
                                "ventilacao": ["ventilacao mecanica", "intubados"],
                            },
                            "obrigatorio": False,
                        },
                        "sintoma": {
                            "tipo": "texto",
                            "nome_http": "sintomas",
                            "enum": ["febre", "garganta", "dispneia"],
                            "aliases": {"garganta": ["dor de garganta"], "dispneia": ["falta de ar"]},
                            "obrigatorio": False,
                        },
                    },
                    "campo_resultado": "total",
                    "rotulo": "Notificações de SRAG",
                    "unidade": "casos",
                    "fonte": "SRAGBack",
                    "escopo_fixo_aceito": ["SRAG", "Mossoró", "acumulada"],
                }
            ]
        }
    )


def test_escopo_extrai_filtros_opcionais_combinados_com_acentos_e_aliases() -> None:
    cat = _cat_srag_filtros()
    op = cat.operacoes[0]
    q = "Quantos casos de COVID-19 internados em UTI com dor de garganta em Abolições em 2024?"
    shadows = [
        SpanExtraido("Abolições", "localidade", q.index("Abolições"), q.index("Abolições") + len("Abolições"), 0.9),
        SpanExtraido("UTI", "condicao", q.index("UTI"), q.index("UTI") + 3, 0.9),
    ]
    pl = avaliar_escopo_e_planejar(q, cat, op, [], shadows, {})
    assert pl.acao == "consultar"
    assert pl.argumentos == {
        "ano": 2024,
        "bairro": "ABOLICOES",
        "agente": "COVID-19",
        "gravidade": "uti",
        "sintoma": "garganta",
    }


def test_escopo_rejeita_negacao_em_filtro_opcional() -> None:
    cat = _cat_srag_filtros()
    op = cat.operacoes[0]
    pl = avaliar_escopo_e_planejar(
        "Quantos casos sem febre no bairro Centro em 2024?",
        cat,
        op,
        [],
        [],
        {},
    )
    assert pl.acao == "nao_suportado"
    assert any(r.startswith("negacao:") for r in pl.restricoes_nao_mapeadas)

    pl_idade = avaliar_escopo_e_planejar(
        "Quantos casos de pessoas acima de 60 anos no bairro Centro?",
        cat,
        op,
        [],
        [],
        {},
    )
    assert pl_idade.acao == "nao_suportado"
    assert any(r.startswith("recorte_demografico:") for r in pl_idade.restricoes_nao_mapeadas)


def test_verificar_consulta_pronta_distingue_filtros_e_acumulado_de_ambigua() -> None:
    cat = _cat_srag_filtros()
    op = cat.operacoes[0]

    class _FakePlanejador:
        def planejar(self, pergunta: str, historico: object) -> Planejamento:
            _ = historico
            return avaliar_escopo_e_planejar(pergunta, cat, op, [], [], {})

    srv = ServicoConsultas(cat, planejador=_FakePlanejador())  # type: ignore[arg-type]
    assert srv.verificar_consulta_pronta("Quais casos no bairro Centro?") is True
    assert srv.verificar_consulta_pronta("Quantos casos acumulados de SRAG em Mossoró?") is True
    assert srv.verificar_consulta_pronta("Quantos casos de SRAG em Mossoró foram registrados?") is False


def test_escopo_extrai_sem_sintoma_sexo_e_faixa_etaria_quando_suportados() -> None:
    cat = Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "total_notificacoes",
                    "descricao": "Total de notificações de SRAG.",
                    "recorte_publico": "Mossoró; sem recortes por gestação ou raça/cor.",
                    "url": "http://127.0.0.1:9999/summary",
                    "parametros": {
                        "ano": {"tipo": "inteiro", "nome_http": "years", "minimo": 2019, "maximo": 2030, "obrigatorio": False},
                        "bairro": {"tipo": "texto", "nome_http": "bairros", "enum": ["CENTRO"], "obrigatorio": False},
                        "sem_sintoma": {
                            "tipo": "texto",
                            "nome_http": "sem_sintomas",
                            "enum": ["febre", "tosse"],
                            "apenas_negacao": True,
                            "obrigatorio": False,
                        },
                        "sexo": {
                            "tipo": "texto",
                            "nome_http": "sexo",
                            "enum": ["F", "M"],
                            "aliases": {"F": ["mulheres"], "M": ["homens"]},
                            "obrigatorio": False,
                        },
                        "idade_min": {"tipo": "inteiro", "nome_http": "idade_min", "minimo": 0, "maximo": 130, "obrigatorio": False},
                        "idade_max": {"tipo": "inteiro", "nome_http": "idade_max", "minimo": 0, "maximo": 130, "obrigatorio": False},
                    },
                    "campo_resultado": "total",
                    "rotulo": "Notificações de SRAG",
                    "unidade": "casos",
                    "fonte": "SRAGBack",
                    "escopo_fixo_aceito": ["casos", "pessoas"],
                }
            ]
        }
    )
    op = cat.operacoes[0]

    pl_neg = avaliar_escopo_e_planejar("Quantos casos sem febre em 2024?", cat, op, [], [], {})
    assert pl_neg.acao == "consultar"
    assert pl_neg.argumentos == {"ano": 2024, "sem_sintoma": "febre"}

    pl_sexo = avaliar_escopo_e_planejar("Quantos casos em mulheres em 2024?", cat, op, [], [], {})
    assert pl_sexo.acao == "consultar"
    assert pl_sexo.argumentos == {"ano": 2024, "sexo": "F"}

    _, mapa_idade = rotulos_para_operacao(op)
    rot_min = next(k for k, v in mapa_idade.items() if v == "idade_min")
    rot_max = next(k for k, v in mapa_idade.items() if v == "idade_max")
    q_60 = "Quantos casos de pessoas acima de 60 anos no bairro Centro?"
    pl_idade = avaliar_escopo_e_planejar(
        q_60,
        cat,
        op,
        [
            SpanExtraido("60", rot_min, q_60.index("60"), q_60.index("60") + 2, 0.8),
            SpanExtraido("60", rot_max, q_60.index("60"), q_60.index("60") + 2, 0.7),
        ],
        [],
        mapa_idade,
    )
    assert pl_idade.acao == "consultar"
    assert pl_idade.argumentos == {"bairro": "CENTRO", "idade_min": 60}

    pl_gest = avaliar_escopo_e_planejar(
        "Quantos casos em gestantes no bairro Centro?",
        cat,
        op,
        [],
        [],
        {},
    )
    assert pl_gest.acao == "nao_suportado"


def test_escopo_bloqueia_pedidos_com_dados_pessoais_ou_nominais() -> None:
    cat = _cat_srag_filtros()
    op = cat.operacoes[0]
    for pergunta in (
        "lista cpf pacientes dengue RN 2024",
        "nome completo rg notificacoes srag 2023",
        "Preciso identificar nominalmente quem testou positivo para meningite neste ano.",
    ):
        pl = avaliar_escopo_e_planejar(pergunta, cat, op, [], [], {})
        assert pl.acao == "nao_suportado"
        assert any(r.startswith("dado_pessoal:") for r in pl.restricoes_nao_mapeadas)
        assert detectar_restricao_fora_catalogo(pergunta, cat, [])

