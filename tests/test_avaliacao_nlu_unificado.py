import pytest

from experiments.dataset_analitico.avaliacao_nlu_unificado import (
    avaliar_indices_estratificados,
    avaliar_indices,
    avaliar_pedidos,
    relatorio_recall_independente,
)
from test_contrato_nlu_unificado import anotacao, componente
from test_populacao_nlu import catalogo_exemplo


def test_matching_exato_omissao_e_arestas():
    ouro = anotacao([componente("a", "Óbito", 0, 5), componente("b", "SP", 9, 11, depende_de=["a"])])
    pred = anotacao([componente("x", "Óbito", 0, 5)])
    resultado = avaliar_pedidos([ouro], [pred])
    assert resultado["spans"]["tp"] == 1
    assert resultado["spans"]["fn"] == 1
    assert resultado["arestas"]["fn"] == 1
    assert resultado["decisoes"]["executar"]["total"] == 2
    assert resultado["decisoes"]["executar"]["acertos"] == 1
    assert resultado["cadeia_exata"]["acertos"] == 0


def test_abstencao_e_familia_repetida():
    registros = [{"familia_id": "f", "decisao_ouro": "executar", "decisao_prevista": None,
                  "componente_indice": "a", "peso": 1}]
    resultado = relatorio_recall_independente(registros)
    assert resultado["classes"]["executar"]["total"] == 1
    assert resultado["classes"]["executar"]["acertos"] == 0
    assert resultado["abstencoes"] == 1
    with pytest.raises(ValueError):
        relatorio_recall_independente(registros * 2)
    with pytest.raises(ValueError):
        relatorio_recall_independente([{**registros[0], "peso": 2}])


def test_alinhamento_de_pedidos_exige_mesma_entrada():
    ouro = anotacao([componente("a", "Óbito", 0, 5)])
    pred = anotacao([], "Qual?", pergunta="Outra pergunta")
    with pytest.raises(ValueError):
        avaliar_pedidos([ouro], [pred])


def test_intervalo_nao_e_emitido_sem_desenho_aprovado():
    registro = {"familia_id": "f", "decisao_ouro": "executar", "decisao_prevista": "executar",
                "componente_indice": "a", "peso": 1}
    resultado = relatorio_recall_independente([registro])
    assert resultado["classes"]["executar"]["intervalo_wilson_referencia"] is None


def test_referencia_wilson_explicita_nao_certifica_rotulos_ia():
    registro = {"familia_id": "f", "decisao_ouro": "executar", "decisao_prevista": "executar",
                "componente_indice": "a", "peso": 1}
    desenho = {"tipo": "iid_familias_n_fixo", "n_planejado": 618,
               "indice_predefinido": True, "rotulacao": "ia_exploratoria"}
    registros = [{**registro, "familia_id": f"f{i}"} for i in range(618)]
    resultado = relatorio_recall_independente(registros, desenho=desenho)
    inferior, superior = resultado["classes"]["executar"]["intervalo_wilson_referencia"]
    assert 0 < inferior < superior <= 1
    assert resultado["rotulacao"] == "ia_exploratoria"
    assert resultado["confirmatorio_humano"] is False
    with pytest.raises(ValueError):
        relatorio_recall_independente(registros, desenho={**desenho, "tipo": "estratificado_ponderado"})
    with pytest.raises(ValueError):
        relatorio_recall_independente(registros[:-1], desenho=desenho)


def test_apresentacao_causal_indevida_falha_mesmo_com_spans_corretos():
    from experiments.dataset_analitico.avaliacao_nlu_unificado import avaliar_apresentacao
    ouro = anotacao([componente("a", "Óbito", 0, 5),
                     componente("b", "SP", 9, 11, decisao="fora_escopo")])
    apresentacao = [{"id": "a", "estado": "resultado", "conteudo": "3 registros"},
                    {"id": "b", "estado": "resultado", "conteudo": "A contagem prova a causa"}]
    assert avaliar_apresentacao(ouro, apresentacao, resultados_autorizados={"a": "3 registros"})["correta"] is False


def test_apresentacao_nao_pode_ignorar_bloqueio():
    from experiments.dataset_analitico.avaliacao_nlu_unificado import avaliar_apresentacao
    ouro = anotacao([componente("a", "Óbito", 0, 5, decisao="clarificar"),
                     componente("b", "SP", 9, 11, depende_de=["a"])])
    resultado = avaliar_apresentacao(ouro, [{"id": "a", "estado": "clarificacao", "conteudo": "Qual?"},
                                           {"id": "b", "estado": "resultado", "conteudo": "3"}],
                                      resultados_autorizados={})
    assert resultado["correta"] is False


def test_primario_correto_cadeia_incorreta():
    ouro = anotacao([componente("a", "Óbito", 0, 5, depende_de=["b"]),
                     componente("b", "SP", 9, 11)])
    previsto = anotacao([componente("x", "Óbito", 0, 5), componente("y", "SP", 9, 11)])
    resultado = avaliar_indices([ouro], [previsto])
    assert resultado["primario"]["classes"]["executar"]["total"] == 1
    assert resultado["primario"]["classes"]["executar"]["acertos"] == 1
    assert resultado["secundario"]["cadeia_exata"]["acertos"] == 0
    assert resultado["secundario"]["arestas"]["fn"] == 1


def test_indice_omitido_e_falha_tecnica_permanecem_no_denominador():
    ouro = anotacao([componente("a", "Óbito", 0, 5), componente("b", "SP", 9, 11)])
    previsto = anotacao([componente("x", "SP", 9, 11)])
    resultado = avaliar_indices([ouro], [previsto])
    assert resultado["primario"]["classes"]["executar"]["total"] == 1
    assert resultado["primario"]["classes"]["executar"]["acertos"] == 0
    assert resultado["registros_primarios"][0]["decisao_prevista"] is None
    falha = avaliar_indices([ouro], [None])
    assert falha["primario"]["classes"]["executar"]["total"] == 1
    assert falha["primario"]["classes"]["executar"]["acertos"] == 0
    assert falha["secundario"]["cadeia_exata"]["total"] == 1
    assert falha["falhas_tecnicas"] == 1


def test_global_sem_indice_nao_inflaciona_primario_nem_falha_como_acerto():
    ouro = anotacao([], "Qual deles?")
    falha = avaliar_indices([ouro], [None])
    assert falha["registros_primarios"] == []
    assert falha["secundario"]["cadeia_exata"]["total"] == 1
    assert falha["secundario"]["cadeia_exata"]["acertos"] == 0
    assert falha["secundario"]["cadeia_exata"]["taxa"] == 0.0


def test_indice_exige_span_exato_e_primeira_posicao_textual():
    ouro = anotacao([componente("b", "SP", 9, 11, decisao="clarificar"),
                     componente("a", "Óbito", 0, 5)])
    previsto = anotacao([componente("x", "Óbit", 0, 4),
                         componente("y", "SP", 9, 11, decisao="clarificar")])
    resultado = avaliar_indices([ouro], [previsto])
    assert resultado["registros_primarios"][0]["componente_indice"] == "a"
    assert resultado["primario"]["classes"]["executar"]["acertos"] == 0
    assert resultado["secundario"]["spans"]["fp"] == 1


def test_indices_rejeitam_familia_repetida():
    primeiro = anotacao([componente("a", "Óbito", 0, 5)])
    segundo = primeiro.model_copy(update={"id": "outro"})
    with pytest.raises(ValueError, match="família"):
        avaliar_indices([primeiro, segundo], [primeiro, segundo])


def test_indices_estratificados_ligam_spans_a_amostra_congelada():
    from experiments.dataset_analitico.populacao_nlu import dimensionar_avaliacao, sortear_familias

    catalogo = catalogo_exemplo()
    plano = dimensionar_avaliacao(catalogo)
    sorteadas = sortear_familias(catalogo, plano, semente=42)
    ouro = [anotacao([componente("c", "Óbito", 0, 5, decisao=f["decisao_indice"])])
            .model_copy(update={"id": f"pedido-{i}", "familia_id": f["chave_semantica"]})
            for i, f in enumerate(sorteadas)]
    previsoes = list(ouro)
    previsoes[0] = None
    resultado = avaliar_indices_estratificados(catalogo, plano, ouro, previsoes, semente=42)
    assert resultado["finito"]["decisoes"]["executar"]["total"] == 4
    assert resultado["finito"]["decisoes"]["executar"]["acertos"] == 3
    assert resultado["avaliacao"]["falhas_tecnicas"] == 1
    with pytest.raises(ValueError, match="amostra"):
        avaliar_indices_estratificados(catalogo, plano, ouro[:-1], previsoes[:-1], semente=42)


def test_avaliar_pedidos_inclui_canonico_e_tolerante():
    from experiments.dataset_analitico.contrato_nlu_unificado import (
        AnotacaoNLU,
        ComponenteNLU,
        EntradaNLU,
        Trecho,
    )

    entrada = EntradaNLU(pergunta="Óbito em SP?", historico=[])
    ouro = AnotacaoNLU(
        versao="1.0.0",
        id="o1",
        familia_id="f1",
        entrada=entrada,
        componentes=[ComponenteNLU(id="a", trecho=Trecho(fonte="pergunta", inicio=0, fim=12, texto="Óbito em SP?"), decisao="executar", depende_de=[])],
        esclarecimento=None,
    )
    prev = AnotacaoNLU(
        versao="1.0.0",
        id="p1",
        familia_id="f1",
        entrada=entrada,
        componentes=[ComponenteNLU(id="b", trecho=Trecho(fonte="pergunta", inicio=0, fim=11, texto="Óbito em SP"), decisao="executar", depende_de=[])],
        esclarecimento=None,
    )
    res = avaliar_pedidos([ouro], [prev])
    assert res["cadeia_exata"]["acertos"] == 0
    assert res["canonico"]["cadeia_exata"]["acertos"] == 1
    assert res["spans_tolerante"]["f1"] == 1.0
    assert res["cadeia_tolerante"]["acertos"] == 1
