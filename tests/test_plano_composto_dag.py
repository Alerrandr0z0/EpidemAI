"""Testes do Estágio 4: plano composto DAG, encadeamento com empates e auto-confirmação."""
from __future__ import annotations

from types import SimpleNamespace
import httpx
import numpy as np

from epidemai.aplicacao.contratos import SubpedidoRoteamento
from epidemai.aplicacao.orquestrador_chat import OrquestradorChat
from epidemai.aplicacao.roteador_nlu import RoteadorHibridoNLU
from epidemai.consultas.catalogo import Catalogo
from epidemai.consultas.orquestrador import ServicoConsultas
from epidemai.consultas.planejador_encoder import PlanejadorEncoder


def _catalogo_dag() -> Catalogo:
    return Catalogo.model_validate(
        {
            "parametros_comuns": {
                "base_filtros": {
                    "bairro": {
                        "tipo": "texto",
                        "nome_http": "bairros",
                        "obrigatorio": False,
                        "enum": ["ABOLICOES", "SANTO ANTONIO", "CENTRO"],
                    },
                    "sexo": {
                        "tipo": "texto",
                        "nome_http": "sexo",
                        "obrigatorio": False,
                        "enum": ["F", "M"],
                        "aliases": {"F": ["mulheres"], "M": ["homens"]},
                    },
                }
            },
            "operacoes": [
                {
                    "id": "total",
                    "descricao": "Total de notificações.",
                    "recorte_publico": "Acervo demonstrativo.",
                    "url": "http://127.0.0.1:9000/metric",
                    "herdar_parametros": ["base_filtros"],
                    "campo_resultado": "valor",
                    "tipo_resultado": "inteiro",
                    "rotulo": "Total de notificações",
                    "unidade": "casos",
                    "fonte": "SRAGBack",
                    "campos_qualidade": {"corte": "data_corte", "completude": "completude"},
                    "metricas_suportadas": ["notificacoes", "casos", "total"],
                },
                {
                    "id": "ranking",
                    "descricao": "Ranking por dimensão.",
                    "recorte_publico": "Acervo demonstrativo.",
                    "url": "http://127.0.0.1:9000/ranking",
                    "herdar_parametros": ["base_filtros"],
                    "parametros": {
                        "dimensao": {
                            "tipo": "texto",
                            "nome_http": "dimensao",
                            "obrigatorio": True,
                            "papel": "dimensao",
                            "enum": ["bairro"],
                            "aliases": {"bairro": ["bairro", "bairros"]},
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
                    "permite_agrupamento": True,
                    "rotulo": "Ranking por bairro",
                    "unidade": "casos",
                    "fonte": "SRAGBack",
                    "campos_qualidade": {"corte": "data_corte", "completude": "completude"},
                    "metricas_suportadas": ["ranking", "predominante", "mais casos"],
                    "dimensoes_suportadas": ["bairro", "bairros"],
                },
                {
                    "id": "proporcao",
                    "descricao": "Percentual de subgrupo.",
                    "recorte_publico": "Acervo demonstrativo.",
                    "url": "http://127.0.0.1:9000/proportion",
                    "herdar_parametros": ["base_filtros"],
                    "parametros": {
                        "alvo_sexo": {
                            "tipo": "texto",
                            "nome_http": "alvo_sexo",
                            "obrigatorio": False,
                            "papel": "alvo",
                            "enum": ["F", "M"],
                            "aliases": {"F": ["mulheres", "feminino"], "M": ["homens"]},
                        }
                    },
                    "campo_resultado": "proporcao",
                    "tipo_resultado": "proporcao",
                    "permite_proporcao": True,
                    "rotulo": "Percentual de casos",
                    "unidade": "casos",
                    "fonte": "SRAGBack",
                    "campos_qualidade": {"corte": "data_corte", "completude": "completude"},
                    "metricas_suportadas": ["percentual", "percentagem", "porcentagem"],
                },
            ],
        }
    )


class _ExtratorVazio:
    def extrair(self, pergunta: str, rotulos: list[str]) -> list:
        _ = pergunta, rotulos
        return []


class _EmbedderConst:
    def encode(
        self,
        textos: list[str],
        *,
        normalize_embeddings: bool = True,
        prompt_name: str | None = None,
    ) -> np.ndarray:
        _ = normalize_embeddings, prompt_name
        return np.ones((len(textos), 4), dtype=np.float32)


def _mock_transport() -> httpx.MockTransport:
    def handler(req: httpx.Request) -> httpx.Response:
        qual = {"data_corte": "2025-12-01", "completude": "99%"}
        if req.url.path == "/metric":
            return httpx.Response(200, json={"valor": 2445, "qualidade": qual})
        if req.url.path == "/ranking":
            return httpx.Response(
                200,
                json={
                    "itens": [
                        {"chave": "ABOLICOES", "valor": 215},
                        {"chave": "SANTO ANTONIO", "valor": 215},
                    ],
                    "qualidade": qual,
                },
            )
        if req.url.path == "/proportion":
            bairro = req.url.params.get("bairros")
            if bairro == "ABOLICOES":
                return httpx.Response(
                    200,
                    json={
                        "proporcao": {"percentual": 47.91, "numerador": 103, "denominador": 215},
                        "qualidade": qual,
                    },
                )
            if bairro == "SANTO ANTONIO":
                return httpx.Response(
                    200,
                    json={
                        "proporcao": {"percentual": 51.16, "numerador": 110, "denominador": 215},
                        "qualidade": qual,
                    },
                )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def _subpedidos_usuario() -> tuple[SubpedidoRoteamento, ...]:
    return (
        SubpedidoRoteamento(id="c0", texto="Quanta notificações há", decisao="clarificar", depende_de=()),
        SubpedidoRoteamento(id="c1", texto="Qual bairro é mais predominante", decisao="clarificar", depende_de=()),
        SubpedidoRoteamento(
            id="c2",
            texto="qual percentagem de caso em mulheres",
            decisao="clarificar",
            depende_de=("c0", "c1"),
        ),
    )


def test_plano_composto_com_empate_confirmacao_unica_e_auto_confirmar() -> None:
    cat = _catalogo_dag()
    plan = PlanejadorEncoder(cat, extrator=_ExtratorVazio(), obter_modelo_embedding=lambda: _EmbedderConst())
    with httpx.Client(transport=_mock_transport()) as client:
        # 1) Modo confirmação explícita: 1 única proposta assinada para os 3 passos
        srv_conf = ServicoConsultas(cat, client=client, planejador=plan, auto_confirmar=False)
        orq_conf = OrquestradorChat(lambda: None, SimpleNamespace(obter=lambda: srv_conf))  # type: ignore[arg-type]
        prop = orq_conf._executar_multi(_subpedidos_usuario())
        assert prop["rota"] == "CONFIRMAR"
        assert prop["proposta_consulta"]["operacao"] == "plano_composto"
        assert len(prop["proposta_consulta"]["passos"]) == 3
        assert prop["proposta_consulta"]["passos"][2]["binding_chave"] == "bairro"
        assert prop["proposta_consulta"]["passos"][2]["fonte_binding"] == "c1"

        # Adulterar token falha fechado
        assert srv_conf.responder("Confirmar", [], confirmacao=prop["proposta_consulta"]["token"] + "x")["motivo"] == "confirmation_invalid"

        # Confirmar 1 vez executa os 3 passos e trata o empate de 1º lugar
        final = srv_conf.responder("Confirmar", [], confirmacao=prop["proposta_consulta"]["token"])
        assert final is not None and final["rota"] == "CONSULTAR"
        assert "2445 casos" in final["resposta"]
        assert "ABOLICOES" in final["resposta"] and "SANTO ANTONIO" in final["resposta"]
        assert "47.91%" in final["resposta"] and "51.16%" in final["resposta"]
        assert "empate" in final["resposta"].lower()
        assert "2025-12-01" in final["resposta"]

        # 2) Modo auto_confirmar=True executa tudo direto sem pedir clique
        srv_auto = ServicoConsultas(cat, client=client, planejador=plan, auto_confirmar=True)
        orq_auto = OrquestradorChat(lambda: None, SimpleNamespace(obter=lambda: srv_auto))  # type: ignore[arg-type]
        direto = orq_auto._executar_multi(_subpedidos_usuario())
        assert direto["rota"] == "CONSULTAR"
        assert "47.91%" in direto["resposta"] and "51.16%" in direto["resposta"]


def test_roteador_promove_multi_componente_quando_media_geometrica_e_catalogo_validam() -> None:
    cat = _catalogo_dag()
    plan = PlanejadorEncoder(cat, extrator=_ExtratorVazio(), obter_modelo_embedding=lambda: _EmbedderConst())
    srv = ServicoConsultas(cat, planejador=plan, auto_confirmar=False)

    comps = [
        SimpleNamespace(id="c0", decisao="clarificar", trecho=SimpleNamespace(texto="Quanta notificações há"), depende_de=[]),
        SimpleNamespace(id="c1", decisao="clarificar", trecho=SimpleNamespace(texto="Qual bairro é mais predominante"), depende_de=[]),
        SimpleNamespace(id="c2", decisao="clarificar", trecho=SimpleNamespace(texto="qual percentagem de caso em mulheres"), depende_de=["c0", "c1"]),
    ]
    nlu_fake = SimpleNamespace(
        predizer=lambda p, h: SimpleNamespace(
            confianca=0.4385,
            seletiva={"aceito_seletivo": False, "motivo_roteamento": "baixa_confianca"},
            anotacao=SimpleNamespace(esclarecimento=None, componentes=comps),
        )
    )
    rot = RoteadorHibridoNLU(
        lambda: nlu_fake,  # type: ignore[arg-type,return-value]
        provedor_consultas=SimpleNamespace(obter=lambda: srv),  # type: ignore[arg-type]
        multi_ativo=lambda: True,
    )
    dec = rot.decidir("Quanta notificações há? Qual bairro é mais predominante? E deste casos, qual percentagem de caso em mulheres", [])
    assert dec.modo == "multi"
    assert len(dec.subpedidos) == 3
