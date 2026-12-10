"""Testes de regressão para os hotfixes P0 do contrato de consultas (Estágio 1)."""
from __future__ import annotations

import numpy as np

from epidemai.aplicacao.roteador_nlu import _historico_texto
from epidemai.consultas.catalogo import Catalogo, Operacao, Parametro
from epidemai.consultas.escopo import avaliar_escopo_e_planejar, rotulos_para_operacao
from epidemai.consultas.orquestrador import ServicoConsultas
from epidemai.consultas.planejador_encoder import _PareadorBekkoLazy


def _catalogo_escalar() -> Catalogo:
    op = Operacao(
        id="srag_total",
        descricao="Total de notificações de SRAG.",
        recorte_publico="Acervo SRAG Mossoró; sem rankings.",
        url="http://127.0.0.1:9000/summary",
        parametros={
            "base": Parametro(
                tipo="texto",
                nome_http="base",
                obrigatorio=False,
                enum=["notificados", "confirmados"],
            ),
            "agente": Parametro(
                tipo="texto",
                nome_http="agents",
                obrigatorio=False,
                enum=["COVID-19", "Influenza"],
            ),
        },
        campo_resultado="total",
        rotulo="Total de casos",
        unidade="casos",
        fonte="SRAGBack",
        metricas_suportadas=["notificacoes", "casos", "total"],
        dimensoes_suportadas=["base", "agente", "bairro"],
    )
    return Catalogo(operacoes=[op])


def test_historico_nlu_remove_boilerplate_de_proposta_e_resultado() -> None:
    historico = [
        {"role": "user", "content": "Quais os 5 bairros com mais casos notificados?"},
        {
            "role": "assistant",
            "content": (
                "Proposta de consulta. Fonte: SRAGBack.\n"
                "Restrições fixas do provedor: " + ("x" * 600)
            ),
        },
        {"role": "user", "content": "Confirmar consulta"},
        {
            "role": "assistant",
            "content": (
                "Total de casos de SRAG em Mossoró: **2445 casos**.\n"
                "Restrições fixas do provedor: " + ("y" * 600)
                + "\nParâmetros desta consulta: {\"base\":\"notificados\"}."
            ),
        },
    ]
    limpo = _historico_texto(historico)
    assert all("Proposta de consulta" not in x for x in limpo)
    assert all("Confirmar consulta" not in x for x in limpo)
    assert all("Restrições fixas" not in x for x in limpo)
    assert limpo == ["Quais os 5 bairros com mais casos notificados?"]
    assert sum(len(x) for x in limpo) <= 400


def test_escopo_bloqueia_ranking_superlativo_e_distribuicao_em_operacao_escalar() -> None:
    cat = _catalogo_escalar()
    op = cat.operacoes[0]
    _, mapa = rotulos_para_operacao(op)
    for pergunta in (
        "Quais os 5 bairros com mais casos notificados?",
        "Qual o bairro com mais casos de COVID-19?",
        "Qual bairro é mais predominante?",
        "Qual a distribuição de casos por vírus?",
        "Qual a percentagem de casos em mulheres?",
        "Qual a tendência semanal de casos?",
    ):
        plano = avaliar_escopo_e_planejar(pergunta, cat, op, [], [], mapa)
        assert plano.acao == "nao_suportado", f"vazou para {plano.acao}: {pergunta}"
        assert plano.restricoes_nao_mapeadas


def test_proposta_nao_escapa_aspas_como_quot_mas_bloqueia_tags_html() -> None:
    cat = _catalogo_escalar()
    srv = ServicoConsultas(cat, planejador=object())  # type: ignore[arg-type]
    from epidemai.consultas.catalogo import Planejamento

    plano = Planejamento(
        acao="consultar",
        operacao="srag_total",
        argumentos={"base": "notificados"},
        esclarecimento=None,
    )
    resp = srv._montar_proposta(plano)
    assert '{"base":"notificados"}' in resp["resposta"]
    assert "&quot;" not in resp["resposta"]


def test_pareador_usa_prompt_assimetrico_quando_suportado() -> None:
    chamadas: list[str | None] = []

    class _EmbedderComPrompt:
        def encode(
            self,
            textos: list[str],
            *,
            normalize_embeddings: bool = True,
            prompt_name: str | None = None,
        ) -> np.ndarray:
            _ = normalize_embeddings
            chamadas.append(prompt_name)
            return np.ones((len(textos), 4), dtype=np.float32)

    op1 = _catalogo_escalar().operacoes[0]
    op2 = op1.model_copy(update={"id": "srag_obitos", "metricas_suportadas": ["obitos"]})
    cat = Catalogo(operacoes=[op1, op2])
    pareador = _PareadorBekkoLazy(obter_modelo_embedding=lambda: _EmbedderComPrompt())
    escolhida = pareador.selecionar("Quantos casos temos?", cat)
    assert escolhida is not None
    assert chamadas == ["document", "query"]
