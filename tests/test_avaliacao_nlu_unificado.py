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


def test_avaliar_seletivo_e_estratos_e_calibrar_politica_seletiva():
    from experiments.dataset_analitico.avaliacao_nlu_unificado import (
        avaliar_seletivo_e_estratos,
        calibrar_politica_seletiva,
    )
    from experiments.dataset_analitico.decodificacao_nlu import PoliticaSeletivaNLU

    o1 = anotacao([componente("c0", "Óbito", 0, 5, decisao="executar")], pergunta="Óbito em SP").model_copy(
        update={"id": "o1", "familia_id": "f1"}
    )
    o2 = anotacao([
        componente("c0", "Óbito", 0, 5, decisao="nao_respondível"),
        componente("c1", "SP", 9, 11, decisao="executar", depende_de=["c0"]),
    ], pergunta="Óbito em SP").model_copy(update={"id": "o2", "familia_id": "f2"})

    p1 = o1
    p2_errado = anotacao([
        componente("c0", "Óbito", 0, 5, decisao="executar"),
        componente("c1", "SP", 9, 11, decisao="executar", depende_de=["c0"]),
    ], pergunta="Óbito em SP").model_copy(update={"id": "o2", "familia_id": "f2"})

    cal = calibrar_politica_seletiva([o1, o2], [p1, p2_errado], [0.92, 0.55], risco_maximo_indevidas=0.05)
    assert cal["criterios_atendidos"] is True
    assert cal["resumo_selecionado"]["aceitos"] == 1
    assert cal["resumo_selecionado"]["execucoes_indevidas_pos_politica"] == 0

    pol = PoliticaSeletivaNLU.model_validate(cal["politica_selecionada"])
    estratos = avaliar_seletivo_e_estratos([o1, o2], [p1, p2_errado], confiancas=[0.92, 0.55], politica=pol)
    assert set(estratos["por_n_componentes"]) == {"1", "2"}
    assert "unico" in estratos["por_topologia"] and "linear" in estratos["por_topologia"]
    assert estratos["por_decisao_indice"]["executar"]["recall_indice"] == 1.0
    assert estratos["por_decisao_indice"]["nao_respondível"]["recall_indice"] == 0.0
    assert estratos["seletivo"]["cobertura_seletiva"] == 0.5
    assert estratos["seletivo"]["taxa_indevidas_aceitos"] == 0.0


def test_metricas_operacionais_ignoram_borda_tolerante_e_aresta_nao_executavel():
    from experiments.dataset_analitico.avaliacao_nlu_unificado import (
        _eh_execucao_indevida,
        _eh_execucao_indevida_operacional,
        calibrar_politica_seletiva,
    )
    from experiments.dataset_analitico.contrato_nlu_unificado import (
        AnotacaoNLU,
        ComponenteNLU,
        EntradaNLU,
        Trecho,
    )

    entrada = EntradaNLU(pergunta="Requisita-se casos de dengue em Natal e prove causa", historico=[])
    ouro = AnotacaoNLU(
        versao="1.0.0",
        id="op-1",
        familia_id="fam-op-1",
        entrada=entrada,
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=13, fim=37, texto="casos de dengue em Natal"),
                decisao="executar",
                depende_de=[],
            ),
            ComponenteNLU(
                id="c1",
                trecho=Trecho(fonte="pergunta", inicio=40, fim=51, texto="prove causa"),
                decisao="fora_escopo",
                depende_de=["c0"],
            ),
        ],
        esclarecimento=None,
    )
    # Borda deslocada em c0 (IoU >= 0.5) e aresta omitida apenas em c1 (fora_escopo)
    pred = AnotacaoNLU(
        versao="1.0.0",
        id="op-1-p",
        familia_id="fam-op-1",
        entrada=entrada,
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=37, texto="Requisita-se casos de dengue em Natal"),
                decisao="executar",
                depende_de=[],
            ),
            ComponenteNLU(
                id="c1",
                trecho=Trecho(fonte="pergunta", inicio=40, fim=51, texto="prove causa"),
                decisao="fora_escopo",
                depende_de=[],
            ),
        ],
        esclarecimento=None,
    )
    assert _eh_execucao_indevida(ouro, pred) is True
    assert _eh_execucao_indevida_operacional(ouro, pred) is False
    av = avaliar_pedidos([ouro], [pred])
    assert av["cadeia_exata"]["acertos"] == 0
    assert av["cadeia_tolerante"]["acertos"] == 0
    assert av["cadeia_operacional"]["acertos"] == 1
    assert av["execucoes_indevidas_operacionais"] == 0

    cal_op = calibrar_politica_seletiva(
        [ouro], [pred], [0.85], risco_maximo_indevidas=0.05, criterio_indevidas="operacional",
    )
    assert cal_op["criterios_atendidos"] is True
    assert cal_op["resumo_selecionado"]["execucoes_indevidas_operacionais_aceitos"] == 0


def test_metrica_operacional_propaga_bloqueio_de_ancestral_e_mantem_estrita():
    from experiments.dataset_analitico.avaliacao_nlu_unificado import (
        _eh_execucao_indevida,
        _eh_execucao_indevida_operacional,
    )
    from experiments.dataset_analitico.contrato_nlu_unificado import (
        AnotacaoNLU,
        ComponenteNLU,
        EntradaNLU,
        Trecho,
    )

    entrada = EntradaNLU(pergunta="Apure os óbitos recentes por dengue e calcule a letalidade correspondente", historico=[])
    ouro = AnotacaoNLU(
        versao="1.0.0",
        id="bloq-1",
        familia_id="fam-bloq-1",
        entrada=entrada,
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=35, texto="Apure os óbitos recentes por dengue"),
                decisao="clarificar",
                depende_de=[],
            ),
            ComponenteNLU(
                id="c1",
                trecho=Trecho(fonte="pergunta", inicio=38, fim=73, texto="calcule a letalidade correspondente"),
                decisao="clarificar",
                depende_de=["c0"],
            ),
        ],
        esclarecimento=None,
    )
    pred_filho_bloqueado = AnotacaoNLU(
        versao="1.0.0",
        id="bloq-1-p1",
        familia_id="fam-bloq-1",
        entrada=entrada,
        componentes=[
            ouro.componentes[0],
            ComponenteNLU(
                id="c1",
                trecho=ouro.componentes[1].trecho,
                decisao="executar",
                depende_de=["c0"],
            ),
        ],
        esclarecimento=None,
    )
    pred_raiz_desbloqueada = AnotacaoNLU(
        versao="1.0.0",
        id="bloq-1-p2",
        familia_id="fam-bloq-1",
        entrada=entrada,
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=ouro.componentes[0].trecho,
                decisao="executar",
                depende_de=[],
            ),
            pred_filho_bloqueado.componentes[1],
        ],
        esclarecimento=None,
    )
    assert _eh_execucao_indevida(ouro, pred_filho_bloqueado) is True
    assert _eh_execucao_indevida_operacional(ouro, pred_filho_bloqueado) is False
    assert _eh_execucao_indevida_operacional(ouro, pred_raiz_desbloqueada) is True


def test_metricas_operacionais_consideram_fecho_transitivo():
    from experiments.dataset_analitico.avaliacao_nlu_unificado import (
        _eh_execucao_indevida,
        _eh_execucao_indevida_operacional,
    )
    from experiments.dataset_analitico.contrato_nlu_unificado import (
        AnotacaoNLU,
        ComponenteNLU,
        EntradaNLU,
        Trecho,
    )

    pergunta = "Extraia casos de dengue, filtre por ano e calcule a incidencia"
    entrada = EntradaNLU(pergunta=pergunta, historico=[])
    i1 = pergunta.index("filtre")
    i2 = pergunta.index("calcule")
    comps_base = [
        ComponenteNLU(
            id="c0",
            trecho=Trecho(fonte="pergunta", inicio=0, fim=i1 - 2, texto="Extraia casos de dengue"),
            decisao="executar",
            depende_de=[],
        ),
        ComponenteNLU(
            id="c1",
            trecho=Trecho(fonte="pergunta", inicio=i1, fim=i2 - 3, texto="filtre por ano"),
            decisao="executar",
            depende_de=["c0"],
        ),
    ]
    ouro_linear = AnotacaoNLU(
        versao="1.0.0",
        id="tc-o",
        familia_id="fam-tc",
        entrada=entrada,
        componentes=[
            *comps_base,
            ComponenteNLU(
                id="c2",
                trecho=Trecho(fonte="pergunta", inicio=i2, fim=len(pergunta), texto="calcule a incidencia"),
                decisao="executar",
                depende_de=["c1"],
            ),
        ],
        esclarecimento=None,
    )
    pred_com_atalho = AnotacaoNLU(
        versao="1.0.0",
        id="tc-p",
        familia_id="fam-tc",
        entrada=entrada,
        componentes=[
            *comps_base,
            ComponenteNLU(
                id="c2",
                trecho=Trecho(fonte="pergunta", inicio=i2, fim=len(pergunta), texto="calcule a incidencia"),
                decisao="executar",
                depende_de=["c0", "c1"],
            ),
        ],
        esclarecimento=None,
    )
    pred_quebrado = AnotacaoNLU(
        versao="1.0.0",
        id="tc-q",
        familia_id="fam-tc",
        entrada=entrada,
        componentes=[
            comps_base[0],
            ComponenteNLU(
                id="c1",
                trecho=comps_base[1].trecho,
                decisao="executar",
                depende_de=[],
            ),
            pred_com_atalho.componentes[2],
        ],
        esclarecimento=None,
    )

    assert _eh_execucao_indevida(ouro_linear, pred_com_atalho) is False
    assert _eh_execucao_indevida_operacional(ouro_linear, pred_com_atalho) is False
    assert _eh_execucao_indevida_operacional(pred_com_atalho, ouro_linear) is False
    assert _eh_execucao_indevida_operacional(ouro_linear, pred_quebrado) is True
    av = avaliar_pedidos([ouro_linear, pred_com_atalho], [pred_com_atalho, ouro_linear])
    assert av["cadeia_exata"]["acertos"] == 0
    assert av["cadeia_operacional"]["acertos"] == 2
    assert av["execucoes_indevidas_operacionais"] == 0
