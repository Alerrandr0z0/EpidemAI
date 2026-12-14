"""Testes unitários offline do PlanejadorEncoder e integração com ServicoConsultas (Etapa 2)."""

from __future__ import annotations

import httpx

from epidemai.consultas.catalogo import Catalogo
from epidemai.consultas.contratos import SpanExtraido
from epidemai.consultas.escopo import rotulos_para_operacao
from epidemai.consultas.orquestrador import ServicoConsultas
from epidemai.consultas.planejador_encoder import PlanejadorEncoder


class _PareadorFake:
    def selecionar(self, pergunta: str, catalogo: Catalogo):
        return catalogo.operacoes[0] if catalogo.operacoes else None


class _ExtratorFake:
    def __init__(self, mapa_respostas: dict[str, list[SpanExtraido]]) -> None:
        self._mapa = mapa_respostas

    def extrair(self, pergunta: str, rotulos: list[str]) -> list[SpanExtraido]:
        return self._mapa.get(pergunta, [])


def _cat() -> Catalogo:
    return Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "contagem_notificacoes",
                    "descricao": "Total de notificações de SRAG em um único ano.",
                    "recorte_publico": "Notificações de SRAG relacionadas a Mossoró.",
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


def test_servico_consultas_com_planejador_encoder_zero_llm() -> None:
    cat = _cat()
    _, mapa = rotulos_para_operacao(cat.operacoes[0])
    rot_ano = next(iter(mapa))
    p_ok = "Quantas notificações em 2024?"
    p_bad = "Quantas notificações de mulheres em 2024?"
    p_clar = "Quantas notificações houve?"

    extrator = _ExtratorFake(
        {
            p_ok: [SpanExtraido("2024", rot_ano, p_ok.index("2024"), p_ok.index("2024") + 4, 0.95)],
            p_bad: [
                SpanExtraido("2024", rot_ano, p_bad.index("2024"), p_bad.index("2024") + 4, 0.95),
                SpanExtraido("mulheres", "filtro_demografico", p_bad.index("mulheres"), p_bad.index("mulheres") + 8, 0.9),
            ],
            p_clar: [],
        }
    )
    planejador = PlanejadorEncoder(cat, pareador=_PareadorFake(), extrator=extrator)
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"total": 42}))
    servico = ServicoConsultas(cat, llm=None, planejador=planejador, client=httpx.Client(transport=transport))

    r_ok = servico.responder(p_ok, [])
    assert r_ok is not None and r_ok["rota"] == "CONFIRMAR"
    token = r_ok["proposta_consulta"]["token"]
    r_exec = servico.responder("confirmar", [], confirmacao=token)
    assert r_exec is not None and r_exec["resultado_consulta"]["valor"] == 42

    r_bad = servico.responder_analitico(p_bad, [])
    assert r_bad["rota"] == "NAO_RESPONDIVEL"
    assert r_bad["motivo"] == "unsupported_by_catalog"

    r_clar = servico.responder_analitico(p_clar, [])
    assert r_clar["rota"] == "CLARIFICAR"

    servico_vazio = ServicoConsultas(
        Catalogo(operacoes=[]),
        llm=None,
        planejador=PlanejadorEncoder(Catalogo(operacoes=[]), pareador=_PareadorFake(), extrator=extrator),
    )
    r_vazio = servico_vazio.responder_analitico(p_ok, [])
    assert r_vazio["rota"] == "NAO_RESPONDIVEL"
    assert r_vazio["motivo"] == "catalog_empty"


def test_verificar_fora_catalogo_ignora_slot_valido_do_catalogo() -> None:
    cat = Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "dengue_uf",
                    "descricao": "Casos de dengue por UF e ano.",
                    "recorte_publico": "Casos notificados de dengue por UF e ano.",
                    "url": "http://127.0.0.1:9999/dengue",
                    "parametros": {
                        "uf": {"tipo": "texto", "nome_http": "uf"},
                        "ano": {"tipo": "inteiro", "nome_http": "ano", "minimo": 2019, "maximo": 2025},
                    },
                    "campo_resultado": "total",
                    "rotulo": "Casos de dengue",
                    "unidade": "casos",
                    "fonte": "Painel Dengue",
                }
            ]
        }
    )
    _, mapa = rotulos_para_operacao(cat.operacoes[0])
    rot_uf = next(k for k, v in mapa.items() if v == "uf")
    p_faltante = "Me mostra os casos de dengue no RN."
    p_fora = "Me mostra os casos de dengue em gestantes no RN."
    extrator = _ExtratorFake(
        {
            p_faltante: [
                SpanExtraido("RN", rot_uf, p_faltante.index("RN"), p_faltante.index("RN") + 2, 0.95),
                SpanExtraido("RN", "localidade_ou_uf", p_faltante.index("RN"), p_faltante.index("RN") + 2, 0.90),
            ],
            p_fora: [
                SpanExtraido("RN", rot_uf, p_fora.index("RN"), p_fora.index("RN") + 2, 0.95),
                SpanExtraido("gestantes", "filtro_demografico", p_fora.index("gestantes"), p_fora.index("gestantes") + 9, 0.90),
            ],
        }
    )
    planejador = PlanejadorEncoder(cat, pareador=_PareadorFake(), extrator=extrator)
    assert planejador.planejar(p_faltante, []).acao != "nao_suportado"
    pl_fora = planejador.planejar(p_fora, [])
    assert pl_fora.acao == "nao_suportado"
    assert pl_fora.restricoes_nao_mapeadas == ["shadow:gestantes"]
