"""Testes do Contrato Declarativo v2 (Estágio 2): tipos ricos, multivalorados, templates e Scope Gate v2."""
from __future__ import annotations

import httpx
import numpy as np
import pytest

from epidemai.consultas.catalogo import Catalogo, ConsultaExternaIndisponivel, executar
from epidemai.consultas.escopo import detectar_intencao_estrutural
from epidemai.consultas.orquestrador import ServicoConsultas
from epidemai.consultas.planejador_encoder import PlanejadorEncoder


def _catalogo_v2() -> Catalogo:
    raw = {
        "parametros_comuns": {
            "filtros_base": {
                "ano": {
                    "tipo": "inteiro",
                    "nome_http": "years",
                    "obrigatorio": False,
                    "multiplo": True,
                    "minimo": 1900,
                    "maximo": 2030,
                    "descricao": "ano epidemiológico",
                },
                "base": {
                    "tipo": "texto",
                    "nome_http": "base",
                    "obrigatorio": False,
                    "enum": ["notificados", "confirmados"],
                },
                "sexo": {
                    "tipo": "texto",
                    "nome_http": "sexo",
                    "obrigatorio": False,
                    "enum": ["F", "M"],
                    "aliases": {"F": ["mulheres", "feminino"], "M": ["homens", "masculino"]},
                },
                "idade_min": {
                    "tipo": "inteiro",
                    "nome_http": "idade_min",
                    "obrigatorio": False,
                    "minimo": 0,
                    "maximo": 130,
                    "aliases_numericos": {"idosos": 60, "idoso": 60},
                },
            }
        },
        "operacoes": [
            {
                "id": "total_casos",
                "descricao": "Total de casos com filtros.",
                "recorte_publico": "Acervo demonstrativo completo.",
                "url": "http://127.0.0.1:9000/metric",
                "herdar_parametros": ["filtros_base"],
                "campo_resultado": "valor",
                "tipo_resultado": "inteiro",
                "rotulo": "Total de casos",
                "unidade": "casos",
                "fonte": "Fonte Demo",
                "metricas_suportadas": ["casos", "notificacoes", "total"],
                "escopo_fixo_aceito": ["notificacoes", "casos", "acumulado"],
            },
            {
                "id": "ranking_dimensao",
                "descricao": "Ranking e distribuição de casos por dimensão.",
                "recorte_publico": "Ranking agregado do acervo demonstrativo.",
                "url": "http://127.0.0.1:9000/ranking",
                "herdar_parametros": ["filtros_base"],
                "parametros": {
                    "dimensao": {
                        "tipo": "texto",
                        "nome_http": "dimensao",
                        "obrigatorio": True,
                        "papel": "dimensao",
                        "enum": ["bairro", "virus", "comorbidade"],
                        "aliases": {
                            "bairro": ["bairros", "bairro"],
                            "virus": ["virus", "agente", "agentes"],
                            "comorbidade": ["comorbidades", "comorbidade"],
                        },
                    },
                    "limite": {
                        "tipo": "inteiro",
                        "nome_http": "limit",
                        "obrigatorio": False,
                        "papel": "limite",
                        "minimo": 1,
                        "maximo": 50,
                    },
                    "ordem": {
                        "tipo": "texto",
                        "nome_http": "order",
                        "obrigatorio": False,
                        "papel": "ordem",
                        "enum": ["desc", "asc"],
                    },
                },
                "campo_resultado": "itens",
                "tipo_resultado": "ranking",
                "campo_chave": "chave",
                "campo_valor": "valor",
                "campos_exibicao": ["obitos"],
                "permite_agrupamento": True,
                "rotulo": "Ranking de casos",
                "unidade": "casos",
                "fonte": "Fonte Demo",
                "campos_qualidade": {"corte": "data_corte", "completude": "completude"},
                "metricas_suportadas": ["ranking", "distribuicao", "mais casos", "predominante"],
                "dimensoes_suportadas": ["bairro", "bairros", "virus", "comorbidade"],
            },
            {
                "id": "proporcao_casos",
                "descricao": "Percentual de um subgrupo dentro do recorte.",
                "recorte_publico": "Proporção calculada pelo provedor.",
                "url": "http://127.0.0.1:9000/proportion",
                "herdar_parametros": ["filtros_base"],
                "parametros": {
                    "alvo_sexo": {
                        "tipo": "texto",
                        "nome_http": "alvo_sexo",
                        "obrigatorio": False,
                        "papel": "alvo",
                        "enum": ["F", "M"],
                        "aliases": {"F": ["mulheres", "feminino"], "M": ["homens", "masculino"]},
                    }
                },
                "campo_resultado": "proporcao",
                "tipo_resultado": "proporcao",
                "permite_proporcao": True,
                "rotulo": "Percentual de casos",
                "unidade": "casos",
                "fonte": "Fonte Demo",
                "metricas_suportadas": ["percentual", "percentagem", "porcentagem", "proporcao"],
            },
            {
                "id": "serie_semanal",
                "descricao": "Tendência e série temporal semanal de casos.",
                "recorte_publico": "Série histórica semanal.",
                "url": "http://127.0.0.1:9000/series",
                "herdar_parametros": ["filtros_base"],
                "campo_resultado": "history",
                "caminho_dados": ["dados", "history"],
                "tipo_resultado": "serie_temporal",
                "campo_chave": "periodo",
                "campo_valor": "total",
                "permite_serie": True,
                "rotulo": "Série temporal de casos",
                "unidade": "casos",
                "fonte": "Fonte Demo",
                "metricas_suportadas": ["tendencia", "serie semanal", "evolucao"],
            },
            {
                "id": "comparacao_anos",
                "descricao": "Comparação de casos entre anos.",
                "recorte_publico": "Comparação entre múltiplos anos.",
                "url": "http://127.0.0.1:9000/compare",
                "herdar_parametros": ["filtros_base"],
                "campo_resultado": "comparacao",
                "tipo_resultado": "comparacao",
                "campo_chave": "periodo",
                "campo_valor": "total",
                "permite_comparacao": True,
                "rotulo": "Comparação anual",
                "unidade": "casos",
                "fonte": "Fonte Demo",
                "metricas_suportadas": ["comparacao", "compare", "diferenca"],
            },
        ],
    }
    return Catalogo.model_validate(raw)


class _ExtratorVazio:
    def extrair(self, pergunta: str, rotulos: list[str]) -> list:
        _ = pergunta, rotulos
        return []


class _EmbedderConstante:
    def encode(
        self,
        textos: list[str],
        *,
        normalize_embeddings: bool = True,
        prompt_name: str | None = None,
    ) -> np.ndarray:
        _ = normalize_embeddings, prompt_name
        return np.ones((len(textos), 4), dtype=np.float32)


def test_catalogo_herda_parametros_comuns_e_falha_em_grupo_inexistente() -> None:
    cat = _catalogo_v2()
    op = next(o for o in cat.operacoes if o.id == "ranking_dimensao")
    assert "ano" in op.parametros
    assert "dimensao" in op.parametros
    assert op.parametros["ano"].multiplo is True

    with pytest.raises(ValueError, match="desconhecido"):
        Catalogo.model_validate(
            {
                "operacoes": [
                    {
                        "id": "x",
                        "descricao": "x",
                        "recorte_publico": "x",
                        "url": "http://127.0.0.1:9000/x",
                        "herdar_parametros": ["nao_existe"],
                        "campo_resultado": "total",
                        "rotulo": "X",
                        "unidade": "u",
                        "fonte": "F",
                    }
                ]
            }
        )


def test_planejador_v2_seleciona_ranking_proporcao_serie_e_comparacao() -> None:
    cat = _catalogo_v2()
    plan = PlanejadorEncoder(
        cat,
        extrator=_ExtratorVazio(),
        obter_modelo_embedding=lambda: _EmbedderConstante(),
    )

    p1 = plan.planejar("Quais os 5 bairros com mais casos notificados?", [])
    assert p1.acao == "consultar"
    assert p1.operacao == "ranking_dimensao"
    assert p1.argumentos == {"base": "notificados", "dimensao": "bairro", "limite": 5, "ordem": "desc"}

    p2 = plan.planejar("Qual bairro é mais predominante?", [])
    assert p2.acao == "consultar"
    assert p2.operacao == "ranking_dimensao"
    assert p2.argumentos == {"dimensao": "bairro", "limite": 1, "ordem": "desc"}

    p3 = plan.planejar("Qual o percentual de casos em mulheres?", [])
    assert p3.acao == "consultar"
    assert p3.operacao == "proporcao_casos"
    assert p3.argumentos == {"alvo_sexo": "F"}  # não duplicou em sexo="F"!

    p4 = plan.planejar("Compare os casos de 2023 e 2024", [])
    assert p4.acao == "consultar"
    assert p4.operacao == "comparacao_anos"
    assert p4.argumentos == {"ano": [2023, 2024]}

    p5 = plan.planejar("Qual a tendência semanal de casos nos últimos meses?", [])
    assert p5.acao == "consultar"
    assert p5.operacao == "serie_semanal"

    p6 = plan.planejar("Quantos casos em idosos em 2024?", [])
    assert p6.acao == "consultar"
    assert p6.operacao == "total_casos"
    assert p6.argumentos == {"ano": 2024, "idade_min": 60}


def test_execucao_http_multivalor_caminho_dados_ranking_e_proporcao() -> None:
    cat = _catalogo_v2()
    urls_chamadas: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls_chamadas.append(str(request.url))
        if request.url.path == "/ranking":
            return httpx.Response(
                200,
                json={
                    "itens": [
                        {"chave": "ABOLICOES", "valor": 215, "obitos": 49},
                        {"chave": "SANTO ANTONIO", "valor": 215, "obitos": 57},
                    ],
                    "qualidade": {"data_corte": "2025-11-30", "completude": "98.5%"},
                },
            )
        if request.url.path == "/proportion":
            return httpx.Response(
                200,
                json={
                    "proporcao": {
                        "percentual": 48.37,
                        "numerador": 104,
                        "denominador": 215,
                        "rotulo_numerador": "mulheres",
                    }
                },
            )
        if request.url.path == "/series":
            return httpx.Response(
                200,
                json={"dados": {"history": [{"periodo": "2025-W01", "total": 12}]}},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        op_rank = next(o for o in cat.operacoes if o.id == "ranking_dimensao")
        res_rank = executar(op_rank, {"dimensao": "bairro", "ano": [2023, 2024], "limite": 5}, client=client)
        assert "years=2023&years=2024" in urls_chamadas[-1]
        assert len(res_rank["valor"]) == 2
        assert res_rank["qualidade"]["corte"] == "2025-11-30"

        op_serie = next(o for o in cat.operacoes if o.id == "serie_semanal")
        res_serie = executar(op_serie, {}, client=client)
        assert res_serie["valor"] == [{"periodo": "2025-W01", "total": 12}]

        srv = ServicoConsultas(
            cat,
            client=client,
            planejador=PlanejadorEncoder(
                cat,
                extrator=_ExtratorVazio(),
                obter_modelo_embedding=lambda: _EmbedderConstante(),
            ),
        )
        prop = srv.responder("Quais os 5 bairros com mais casos notificados?", [])
        assert prop is not None and prop["rota"] == "CONFIRMAR"
        token = prop["proposta_consulta"]["token"]
        final = srv.responder("Confirmar consulta", [], confirmacao=token)
        assert final is not None and final["rota"] == "CONSULTAR"
        assert "| # | chave | valor | obitos |" in final["resposta"]
        assert "ABOLICOES" in final["resposta"]
        assert "2025-11-30" in final["resposta"]

        prop_pct = srv.responder("Qual o percentual de casos em mulheres?", [])
        assert prop_pct is not None and prop_pct["rota"] == "CONFIRMAR"
        final_pct = srv.responder("Confirmar consulta", [], confirmacao=prop_pct["proposta_consulta"]["token"])
        assert final_pct is not None
        assert "**48.37%** (104 de 215 casos — mulheres)" in final_pct["resposta"]


def test_detectar_intencao_estrutural_e_validacao_contrato_invalido() -> None:
    assert detectar_intencao_estrutural("Quais os 5 bairros com mais casos?") == "ranking"
    assert detectar_intencao_estrutural("Qual a percentagem de mulheres?") == "proporcao"
    assert detectar_intencao_estrutural("Compare 2023 e 2024") == "comparacao"
    assert detectar_intencao_estrutural("Qual a tendência semanal?") == "serie_temporal"
    assert detectar_intencao_estrutural("Quantos casos em 2024?") is None

    cat = _catalogo_v2()
    op_prop = next(o for o in cat.operacoes if o.id == "proporcao_casos")
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"proporcao": {"percentual": -1}}))
    with httpx.Client(transport=transport) as client:
        with pytest.raises(ConsultaExternaIndisponivel):
            executar(op_prop, {}, client=client)
