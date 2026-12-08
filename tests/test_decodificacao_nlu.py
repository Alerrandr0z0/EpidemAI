import math

import pytest
import torch

from epidemai.nlu.contrato_nlu_unificado import EntradaNLU
from epidemai.nlu.decodificacao_nlu import (
    LimiaresNLU,
    decodificar,
    para_pedido_misto,
)
from epidemai.nlu.resolucao_mista import resolver_pedido
from epidemai.nlu.tokens_nlu import preparar_entrada
from test_tokens_nlu import TokenizerFalso

LIMIARES = LimiaresNLU(bio=0.5, decisao=0.5, dependencia=0.5, margem_dependencia=0.1)


def tokens_de(pergunta: str) -> dict:
    tokens = preparar_entrada(
        EntradaNLU(pergunta=pergunta, historico=[]),
        TokenizerFalso(), limite=32, orcamento_tokens=200,
    )
    return tokens


def logits_bio(labels: list[int]) -> torch.Tensor:
    linhas = []
    for label in labels:
        linha = [-10.0, -10.0, -10.0]
        linha[label] = 10.0
        linhas.append(linha)
    return torch.tensor(linhas)


def logits_decisoes(classes: list[int]) -> torch.Tensor:
    linhas = []
    for classe in classes:
        linha = [-10.0, -10.0, -10.0, -10.0]
        linha[classe] = 10.0
        linhas.append(linha)
    return torch.tensor(linhas)


def logits_dependencias(valores: list[list[float]]) -> torch.Tensor:
    matriz = torch.tensor(valores, dtype=torch.float32)
    quantidade = matriz.shape[0]
    return matriz.masked_fill(torch.eye(quantidade, dtype=torch.bool), -10.0)


def saidas(bio: torch.Tensor, decisoes: torch.Tensor, dependencias: torch.Tensor) -> dict:
    return {"bio": bio, "decisoes": decisoes, "dependencias": dependencias}


def test_decomposicao_insegura_esclarece():
    pergunta = "Óbito em SP"
    tokens = tokens_de(pergunta)
    decisoes = logits_decisoes([0, 0])
    dependencias = logits_dependencias([[0.0, 0.0], [0.0, 0.0]])

    casos = []
    casos.append(saidas(logits_bio([2, 0, 0]), decisoes, dependencias))
    casos.append(saidas(torch.zeros(3, 3), decisoes, dependencias))
    casos.append(saidas(torch.full((3, 3), float("nan")), decisoes, dependencias))
    casos.append(saidas(logits_bio([0, 0, 0]), torch.empty((0, 4)), torch.empty((0, 0))))
    excesso = dict(tokens)
    excesso["excesso"] = True
    casos.append((excesso, saidas(logits_bio([1, 0, 1]), decisoes, dependencias)))

    for caso in casos:
        if isinstance(caso, tuple):
            tokens_caso, saidas_caso = caso
        else:
            tokens_caso, saidas_caso = tokens, caso
        previsao = decodificar(
            EntradaNLU(pergunta=pergunta, historico=[]), tokens_caso, saidas_caso, LIMIARES,
        )
        assert previsao.componentes == []
        assert previsao.esclarecimento


def test_dependencia_ambigua_ou_ciclica_esclarece():
    pergunta = "Óbito em SP"
    tokens = tokens_de(pergunta)
    bio = logits_bio([1, 0, 1])
    decisoes = logits_decisoes([0, 0])

    p = 0.55
    logit = math.log(p / (1 - p))
    ambigua = logits_dependencias([[0.0, logit], [logit, 0.0]])
    previsao = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]), tokens, saidas(bio, decisoes, ambigua), LIMIARES,
    )
    assert previsao.componentes == []
    assert "depend" in previsao.esclarecimento.lower()

    ciclica = logits_dependencias([[0.0, 10.0], [10.0, 0.0]])
    previsao = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]), tokens, saidas(bio, decisoes, ciclica), LIMIARES,
    )
    assert previsao.componentes == []
    assert "ciclo" in previsao.esclarecimento.lower()


def test_parcial_nao_autoriza():
    pergunta = "Óbito em SP e casos"
    tokens = tokens_de(pergunta)
    bio = logits_bio([1, 0, 1, 0, 1])
    decisoes = logits_decisoes([0, 2, 0])
    dependencias = logits_dependencias([[-10.0, -10.0, -10.0], [-10.0, -10.0, -10.0], [-10.0, 10.0, -10.0]])

    previsao = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]), tokens, saidas(bio, decisoes, dependencias), LIMIARES,
    )
    assert [c.decisao for c in previsao.componentes] == ["executar", "fora_escopo", "executar"]
    assert previsao.componentes[2].depende_de == ["c1"]

    pedido = para_pedido_misto(previsao)
    estados = {item["id"]: item["estado"] for item in resolver_pedido(pedido, resultados={})}

    assert estados["c0"] == "aguardando_resultado"
    assert estados["c1"] == "recusa"
    assert estados["c2"] == "bloqueado"
    assert all("resultado" not in item["conteudo"].lower() for item in resolver_pedido(pedido, resultados={}))


def test_para_pedido_misto_de_esclarecimento_nao_cria_componentes():
    pergunta = "Óbito em SP"
    tokens = tokens_de(pergunta)
    previsao = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]),
        tokens,
        saidas(torch.zeros(3, 3), logits_decisoes([0, 0]), logits_dependencias([[0.0, 0.0], [0.0, 0.0]])),
        LIMIARES,
    )
    pedido = para_pedido_misto(previsao)

    assert pedido.componentes == []
    assert pedido.esclarecimento_decomposicao == previsao.esclarecimento


def test_limiares_invalidos():
    with pytest.raises(ValueError):
        LimiaresNLU(bio=1.1, decisao=0.5, dependencia=0.5, margem_dependencia=0.1)
    with pytest.raises(ValueError):
        LimiaresNLU(bio=0.5, decisao=0.5, dependencia=0.5, margem_dependencia=-0.1)


def test_ciclo_profundo_dentro_do_orcamento_esclarece_sem_recursao():
    n = 1100
    entrada = EntradaNLU(pergunta=" ".join(["x"] * n), historico=[])
    tokens = preparar_entrada(entrada, TokenizerFalso(), limite=512, orcamento_tokens=2048)
    dep = torch.full((n, n), -10.)
    for i in range(n):
        dep[i, (i + 1) % n] = 10.
    previsao = decodificar(entrada, tokens,
                          saidas(logits_bio([1] * n), logits_decisoes([0] * n), dep), LIMIARES)
    assert previsao.componentes == []
    assert "ciclo" in previsao.esclarecimento.lower()


def test_viterbi_recupera_borda_com_lookahead():
    pergunta = "Óbito em SP"
    tokens = tokens_de(pergunta)
    bio = torch.log(torch.tensor([
        [0.45, 0.42, 0.13],
        [0.01, 0.01, 0.98],
        [0.01, 0.01, 0.98],
    ]))
    previsao = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]),
        tokens,
        saidas(bio, logits_decisoes([0]), logits_dependencias([[0.0]])),
        LIMIARES,
    )
    assert len(previsao.componentes) == 1
    assert previsao.componentes[0].trecho.texto == "Óbito em SP"


def test_viterbi_suprime_transicao_o_para_i_isolada():
    pergunta = "Óbito de e casos"
    tokens = tokens_de(pergunta)
    bio = torch.log(torch.tensor([
        [0.01, 0.98, 0.01],
        [0.98, 0.01, 0.01],
        [0.46, 0.04, 0.50],
        [0.01, 0.98, 0.01],
    ]))
    previsao = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]),
        tokens,
        saidas(bio, logits_decisoes([0, 0]), logits_dependencias([[-10.0, -10.0], [-10.0, -10.0]])),
        LIMIARES,
    )
    assert [c.trecho.texto for c in previsao.componentes] == ["Óbito", "casos"]


def test_historico_incerto_nao_derruba_pergunta_confiante():
    entrada = EntradaNLU(pergunta="Óbito em SP", historico=["Turno anterior"])
    tokens = preparar_entrada(entrada, TokenizerFalso(), limite=32, orcamento_tokens=200)
    bio = torch.cat([
        torch.zeros(2, 3),
        logits_bio([1, 2, 2]),
    ], dim=0)
    previsao = decodificar(
        entrada,
        tokens,
        saidas(bio, logits_decisoes([0]), logits_dependencias([[0.0]])),
        LIMIARES,
    )
    assert len(previsao.componentes) == 1
    assert previsao.componentes[0].trecho.texto == "Óbito em SP"


def test_extrair_spans_apara_pontuacao_borda_e_alinha_subwords_e_historico():
    class TokenizerSubword(TokenizerFalso):
        def __call__(self, texto, **kwargs):
            if texto == "Casos em SP?":
                return {
                    "input_ids": [11, 12, 13, 14, 15],
                    "offset_mapping": [(0, 2), (2, 5), (6, 8), (9, 11), (11, 12)],
                }
            return super().__call__(texto, **kwargs)

    entrada = EntradaNLU(pergunta="Casos em SP?", historico=["Turno"])
    tokens = preparar_entrada(entrada, TokenizerSubword(), limite=32, orcamento_tokens=200)
    # historico ("Turno"): logit B alto espúrio; pergunta: "Ca" (O), "sos" (B), "em" (I), "SP" (I), "?" (I)
    bio = logits_bio([1, 0, 1, 2, 2, 2])
    previsao = decodificar(
        entrada,
        tokens,
        saidas(bio, logits_decisoes([0]), logits_dependencias([[0.0]])),
        LIMIARES,
    )
    assert len(previsao.componentes) == 1
    assert previsao.componentes[0].trecho.texto == "Casos em SP"

    # Quando p0 tem maior massa em I com histórico presente, concentra em B sem derrubar o span
    bio_i_inicio = logits_bio([2, 2, 2, 2, 2, 0])
    prev_i = decodificar(
        entrada,
        tokens,
        saidas(bio_i_inicio, logits_decisoes([0]), logits_dependencias([[0.0]])),
        LIMIARES,
    )
    assert len(prev_i.componentes) == 1
    assert prev_i.componentes[0].trecho.texto == "Casos em SP"


def test_extrair_spans_nao_aborta_por_token_o_ambiguo_fora_do_span():
    pergunta = "Óbito em SP"
    tokens = tokens_de(pergunta)
    # "Óbito" (B=0.95), "em" (O=0.35 mas ainda vence Viterbi sobre I), "SP" (B=0.95)
    bio = torch.log(torch.tensor([
        [0.02, 0.95, 0.03],
        [0.35, 0.33, 0.32],
        [0.02, 0.95, 0.03],
    ]))
    previsao = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]),
        tokens,
        saidas(bio, logits_decisoes([0, 0]), logits_dependencias([[-10.0, -10.0], [-10.0, -10.0]])),
        LimiaresNLU(bio=0.6, decisao=0.5, dependencia=0.5, margem_dependencia=0.1),
    )
    assert [c.trecho.texto for c in previsao.componentes] == ["Óbito", "SP"]


def test_decodificacao_dag_resolve_ciclo_pela_aresta_mais_forte():
    from epidemai.nlu.decodificacao_nlu import calcular_confianca_saidas

    pergunta = "Óbito em SP"
    tokens = tokens_de(pergunta)
    bio = logits_bio([1, 0, 1])
    # Aresta (1->0) muito forte (logit 4.0 -> p~0.982) e reversa (0->1) mais fraca (logit 0.5 -> p~0.622)
    deps = logits_dependencias([[-10.0, 0.5], [4.0, -10.0]])
    lim = LimiaresNLU(bio=0.5, decisao=0.5, dependencia=0.5, margem_dependencia=0.05)

    # Modo legado ainda rejeita como ciclo
    legado = decodificar(EntradaNLU(pergunta=pergunta, historico=[]), tokens, saidas(bio, logits_decisoes([0, 0]), deps), lim)
    assert legado.esclarecimento is not None

    # Modo DAG escolhe (1->0) e descarta (0->1) sem formar ciclo
    dag = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]),
        tokens,
        saidas(bio, logits_decisoes([0, 0]), deps),
        lim,
        decodificacao_dag=True,
    )
    assert dag.esclarecimento is None
    assert dag.componentes[0].depende_de == []
    assert dag.componentes[1].depende_de == ["c0"]

    conf = calcular_confianca_saidas(saidas(bio, logits_decisoes([0, 0]), deps), [(0, 1), (2, 3)])
    assert 0.0 <= conf <= 1.0
    conf_baixa = calcular_confianca_saidas(
        saidas(bio, logits_decisoes([0, 0]), logits_dependencias([[-10.0, 0.02], [4.0, -10.0]])),
        [(0, 1), (2, 3)],
    )
    assert conf_baixa < conf


def test_politica_seletiva_valida_e_roteia_por_confianca_e_componentes():
    from epidemai.nlu.decodificacao_nlu import (
        PoliticaSeletivaNLU,
        aplicar_politica_seletiva,
    )

    with pytest.raises(ValueError):
        PoliticaSeletivaNLU(limiar_confianca=1.2)
    with pytest.raises(ValueError):
        PoliticaSeletivaNLU(max_componentes_aceitos=True)
    with pytest.raises(ValueError):
        PoliticaSeletivaNLU(desconhecido=1)

    pergunta = "Óbito em SP"
    tokens = tokens_de(pergunta)
    anot = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]),
        tokens,
        saidas(logits_bio([1, 0, 1]), logits_decisoes([0, 0]), logits_dependencias([[-10.0, -10.0], [10.0, -10.0]])),
        LIMIARES,
        decodificacao_dag=True,
    )
    pol_clar = PoliticaSeletivaNLU(limiar_confianca=0.8, max_componentes_aceitos=2, acao_fallback="clarificar")
    aceita, meta_aceita = aplicar_politica_seletiva(anot, confianca_cadeia=0.85, politica=pol_clar)
    assert aceita == anot
    assert meta_aceita == {
        "aceito_seletivo": True, "motivo_roteamento": "aceito",
        "confianca_cadeia": 0.85, "n_componentes_original": 2,
    }

    clarificada, meta_baixa = aplicar_politica_seletiva(anot, confianca_cadeia=0.6, politica=pol_clar)
    assert meta_baixa["aceito_seletivo"] is False
    assert meta_baixa["motivo_roteamento"] == "baixa_confianca"
    assert [c.decisao for c in clarificada.componentes] == ["clarificar", "clarificar"]
    assert clarificada.componentes[1].depende_de == ["c0"]

    pol_max1 = PoliticaSeletivaNLU(limiar_confianca=0.5, max_componentes_aceitos=1, acao_fallback="abster")
    abstida, meta_comp = aplicar_politica_seletiva(anot, confianca_cadeia=0.95, politica=pol_max1)
    assert meta_comp["aceito_seletivo"] is False
    assert meta_comp["motivo_roteamento"] == "excesso_componentes"
    assert abstida.componentes == []
    assert abstida.esclarecimento is not None

    _, meta_abst_mod = aplicar_politica_seletiva(abstida, confianca_cadeia=0.95, politica=pol_clar)
    assert meta_abst_mod["motivo_roteamento"] == "absteve_modelo"


def test_absorver_spans_ponte_transfere_dependencias_e_mantem_dag():
    pergunta = "Casos SP com base nisso calcule"
    tokens = tokens_de(pergunta)
    # 6 tokens: Casos(B) SP(I) com(B) base(I) nisso(I) calcule(B)
    bio = logits_bio([1, 2, 1, 2, 2, 1])
    # ponte (c1='com base nisso') depende de c0; c2 ('calcule') veio sem aresta direta
    decisoes = logits_decisoes([0, 0, 0])
    deps = logits_dependencias([
        [-10.0, -10.0, -10.0],
        [10.0, -10.0, -10.0],
        [-10.0, -10.0, -10.0],
    ])
    sem_abs = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]),
        tokens,
        saidas(bio, decisoes, deps),
        LIMIARES,
        decodificacao_dag=True,
        absorver_spans_ponte=False,
    )
    assert [c.trecho.texto for c in sem_abs.componentes] == ["Casos SP", "com base nisso", "calcule"]

    com_abs = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]),
        tokens,
        saidas(bio, decisoes, deps),
        LIMIARES,
        decodificacao_dag=True,
        absorver_spans_ponte=True,
    )
    assert com_abs.esclarecimento is None
    assert [c.trecho.texto for c in com_abs.componentes] == ["Casos SP", "calcule"]
    assert com_abs.componentes[1].depende_de == ["c0"]


def test_fallback_por_componente_e_margem_em_nao_executavel():
    pergunta = "Óbito em SP"
    tokens = tokens_de(pergunta)
    bio = logits_bio([1, 0, 1])
    # c0 confiante (executar), c1 incerto (< 0.5)
    decisoes_mistas = torch.tensor([[10.0, -10.0, -10.0, -10.0], [0.1, 0.0, 0.0, 0.0]])
    deps = logits_dependencias([[-10.0, -10.0], [-10.0, -10.0]])

    global_clar = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]), tokens, saidas(bio, decisoes_mistas, deps), LIMIARES,
        fallback_por_componente=False,
    )
    assert global_clar.componentes == []

    gradual = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]), tokens, saidas(bio, decisoes_mistas, deps), LIMIARES,
        fallback_por_componente=True,
    )
    assert [c.decisao for c in gradual.componentes] == ["executar", "clarificar"]

    # Todos incertos -> esclarecimento global mesmo com fallback_por_componente=True
    todos_incertos = torch.zeros((2, 4))
    assert decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]), tokens, saidas(bio, todos_incertos, deps), LIMIARES,
        fallback_por_componente=True,
    ).componentes == []

    # Aresta em zona de margem (p=0.52) cujo destino é fora_escopo não aborta quando decodificacao_dag=True
    dec_fe = logits_decisoes([0, 2])
    logit_amb = math.log(0.52 / 0.48)
    deps_amb = logits_dependencias([[-10.0, -10.0], [logit_amb, -10.0]])
    abortado = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]), tokens, saidas(bio, dec_fe, deps_amb), LIMIARES,
        decodificacao_dag=False,
    )
    assert abortado.componentes == []
    aceito_dag = decodificar(
        EntradaNLU(pergunta=pergunta, historico=[]), tokens, saidas(bio, dec_fe, deps_amb), LIMIARES,
        decodificacao_dag=True,
    )
    assert [c.decisao for c in aceito_dag.componentes] == ["executar", "fora_escopo"]
    assert aceito_dag.componentes[1].depende_de == ["c0"]


def test_pos_decodificacao_v6_autos_preambulo_bordas_e_reducao_transitiva():
    from epidemai.nlu.decodificacao_nlu import (
        _pos_sanear_trechos_v6,
        _refinar_arestas_transitivas_v6,
    )

    # 1. Fusão de verbo administrativo cindido antes de " aos autos "
    p_autos = "Junte-se aos autos o laudo medico"
    toks_autos = tokens_de(p_autos)
    # tokens: ["Junte", "-", "se", "aos", "autos", "o", "laudo", "medico"] -> 8 tokens
    bio_autos = logits_bio([1, 2, 2, 0, 0, 1, 2, 2])
    res_autos = decodificar(
        EntradaNLU(pergunta=p_autos, historico=[]),
        toks_autos,
        saidas(bio_autos, logits_decisoes([0, 2]), logits_dependencias([[-10.0, -10.0], [10.0, -10.0]])),
        LIMIARES,
        decodificacao_dag=True,
        absorver_spans_ponte=True,
    )
    assert len(res_autos.componentes) == 1
    assert res_autos.componentes[0].trecho.texto == p_autos
    assert res_autos.componentes[0].decisao == "fora_escopo"

    # 2. Absorção de preâmbulo clínico antes de pergunta interrogativa
    p_clin = "Paciente 68 anos: qual dose tomar?"
    toks_clin = tokens_de(p_clin)
    # tokens: ["Paciente", "68", "anos", ":", "qual", "dose", "tomar", "?"] -> 8 tokens
    bio_clin = logits_bio([1, 2, 2, 0, 1, 2, 2, 2])
    res_clin = decodificar(
        EntradaNLU(pergunta=p_clin, historico=[]),
        toks_clin,
        saidas(bio_clin, logits_decisoes([2, 2]), logits_dependencias([[-10.0, -10.0], [-10.0, -10.0]])),
        LIMIARES,
        decodificacao_dag=True,
        absorver_spans_ponte=True,
    )
    assert [c.trecho.texto for c in res_clin.componentes] == ["qual dose tomar"]

    # 3. Normalização canônica v6 de bordas (_pos_sanear_trechos_v6)
    p_borda = "Informe os casos e com base nisso, calcule a media"
    ent_borda = EntradaNLU(pergunta=p_borda, historico=[])
    i_casos = p_borda.index("os casos")
    f_casos = i_casos + len("os casos")
    i_ponte = p_borda.index("com base nisso, calcule a media")
    saneados = _pos_sanear_trechos_v6(
        ent_borda,
        [(i_casos, f_casos, "os casos"), (i_ponte, len(p_borda), p_borda[i_ponte:])],
    )
    assert [t[2] for t in saneados] == ["Informe os casos", "calcule a media"]

    # 4. Redução transitiva seletiva sem pista vs recuperação de losango em letalidade
    trechos_sem_pista = [(0, 10, "busque A"), (12, 22, "filtre B"), (24, 34, "liste B")]
    probs_podar = torch.tensor([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [0.72, 0.95, 0.0]])
    assert _refinar_arestas_transitivas_v6(trechos_sem_pista, [(1, 0), (2, 0), (2, 1)], probs_podar) == [(1, 0), (2, 1)]

    trechos_letal = [(0, 10, "busque A"), (12, 22, "apure obitos"), (24, 45, "calcule a letalidade")]
    probs_rec = torch.tensor([[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [0.35, 0.95, 0.0]])
    assert _refinar_arestas_transitivas_v6(trechos_letal, [(1, 0), (2, 1)], probs_rec) == [(1, 0), (2, 0), (2, 1)]


def test_pos_sanear_remove_preambulo_cortesia_e_justificativa_documental():
    from epidemai.nlu.decodificacao_nlu import JUSTIFICATIVAS, _pos_sanear_trechos_v6

    assert "documental" in JUSTIFICATIVAS and JUSTIFICATIVAS["documental"].strip()
    pergunta = "Por favor, conte os casos em 2024"
    ent = EntradaNLU(pergunta=pergunta, historico=[])
    saneados = _pos_sanear_trechos_v6(ent, [(0, len(pergunta), pergunta)])
    assert [t[2] for t in saneados] == ["conte os casos em 2024"]


def test_dags_validos_enumeracao_exata_543():
    from epidemai.nlu.decodificacao_nlu import _dags_validos

    assert [len(_dags_validos(n)) for n in (1, 2, 3, 4)] == [1, 3, 25, 543]


def test_decodificar_arestas_dag_global_recupera_convergente_e_4_nos():
    from epidemai.nlu.decodificacao_nlu import MSG_DEPENDENCIA

    pergunta = "alfa beta gama delta"
    entrada = EntradaNLU(pergunta=pergunta, historico=[])
    tokens = tokens_de(pergunta)
    bio = logits_bio([1, 1, 1, 1])
    dec = logits_decisoes([0, 0, 0, 0])
    # Diamante/convergente 4 nós: c1->c0, c2->c0, c3->c1, c3->c2; par cíclico c0->c1 na faixa incerta (0.49).
    p_forte = math.log(0.90 / 0.10)
    p_baixo = math.log(0.05 / 0.95)
    p_incerto = math.log(0.49 / 0.51)
    dep = logits_dependencias([
        [p_baixo, p_incerto, p_baixo, p_baixo],
        [p_forte, p_baixo, p_baixo, p_baixo],
        [p_forte, p_baixo, p_baixo, p_baixo],
        [p_baixo, p_forte, p_forte, p_baixo],
    ])
    pacote = saidas(bio, dec, dep)

    guloso = decodificar(entrada, tokens, pacote, LIMIARES, decodificacao_dag=True)
    assert guloso.componentes == []
    assert guloso.esclarecimento == MSG_DEPENDENCIA

    global_dag = decodificar(entrada, tokens, pacote, LIMIARES, decodificacao_global_dag=True)
    assert global_dag.esclarecimento is None
    assert [c.depende_de for c in global_dag.componentes] == [[], ["c0"], ["c0"], ["c1", "c2"]]

    # Par acíclico factível (c2 -> c1) na faixa incerta continua sendo bloqueado.
    dep_ambiguo = dep.clone()
    dep_ambiguo[2, 1] = p_incerto
    incerto = decodificar(entrada, tokens, saidas(bio, dec, dep_ambiguo), LIMIARES, decodificacao_global_dag=True)
    assert incerto.componentes == []
    assert incerto.esclarecimento == MSG_DEPENDENCIA


def test_calcular_confianca_saidas_margem_dag_nao_deflaciona_por_par_ciclico():
    from epidemai.nlu.decodificacao_nlu import calcular_confianca_saidas

    tokens = tokens_de("alfa beta gama delta")
    spans = [(0, 1), (1, 2), (2, 3), (3, 4)]
    bio = logits_bio([1, 1, 1, 1])
    dec = logits_decisoes([0, 0, 0, 0])
    p_forte = math.log(0.90 / 0.10)
    p_baixo = math.log(0.05 / 0.95)
    p_incerto = math.log(0.49 / 0.51)
    dep = logits_dependencias([
        [p_baixo, p_incerto, p_baixo, p_baixo],
        [p_forte, p_baixo, p_baixo, p_baixo],
        [p_forte, p_baixo, p_baixo, p_baixo],
        [p_baixo, p_forte, p_forte, p_baixo],
    ])
    pacote = saidas(bio, dec, dep)

    conf_min = calcular_confianca_saidas(pacote, spans)
    conf_dag = calcular_confianca_saidas(pacote, spans, limiares=LIMIARES, modo_confianca="margem_dag")
    assert conf_min < 0.05
    assert conf_dag >= 0.79

    # Se a aresta incerta for uma transição acíclica factível (c2 -> c1), a confiança cai adequadamente.
    dep_factivel = dep.clone()
    dep_factivel[2, 1] = p_incerto
    conf_factivel = calcular_confianca_saidas(
        saidas(bio, dec, dep_factivel), spans, limiares=LIMIARES, modo_confianca="margem_dag",
    )
    assert conf_factivel < 0.05
    assert tokens["excesso"] is False


def test_temperatura_decisao_e_energia_ood_politica_seletiva():
    from epidemai.nlu.decodificacao_nlu import (
        PoliticaSeletivaNLU,
        aplicar_politica_seletiva,
        calcular_confianca_saidas,
        calcular_energia_decisoes,
    )

    tokens = tokens_de("Óbito em SP")
    spans = [(0, 1), (2, 3)]
    bio = logits_bio([1, 0, 1])
    deps = logits_dependencias([[-10.0, -10.0], [-10.0, -10.0]])
    # Logits moderados vs logits baixos (OOD)
    dec_ind = torch.tensor([[4.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0]])
    dec_ood = torch.tensor([[0.3, 0.25, 0.2, 0.1], [4.0, 0.0, 0.0, 0.0]])

    conf_t1 = calcular_confianca_saidas(saidas(bio, dec_ind, deps), spans, temperatura_decisao=1.0)
    conf_t2 = calcular_confianca_saidas(saidas(bio, dec_ind, deps), spans, temperatura_decisao=2.0)
    assert conf_t2 < conf_t1

    e_ind = calcular_energia_decisoes(saidas(bio, dec_ind, deps), spans, temperatura_decisao=1.0)
    e_ood = calcular_energia_decisoes(saidas(bio, dec_ood, deps), spans, temperatura_decisao=1.0)
    assert e_ind is not None and e_ood is not None
    assert e_ood > e_ind

    anot = decodificar(EntradaNLU(pergunta="Óbito em SP", historico=[]), tokens, saidas(bio, dec_ind, deps), LIMIARES)
    pol = PoliticaSeletivaNLU(limiar_confianca=0.0, max_componentes_aceitos=4, acao_fallback="clarificar")
    _, meta_ind = aplicar_politica_seletiva(
        anot, confianca_cadeia=0.9, politica=pol, energia_max=e_ind, limiar_energia=-2.5
    )
    _, meta_ood = aplicar_politica_seletiva(
        anot, confianca_cadeia=0.9, politica=pol, energia_max=e_ood, limiar_energia=-2.5
    )
    assert meta_ind["aceito_seletivo"] is True
    assert meta_ood["aceito_seletivo"] is False
    assert meta_ood["motivo_roteamento"] == "energia_ood"

    with pytest.raises(ValueError, match="temperatura_decisao"):
        calcular_confianca_saidas(saidas(bio, dec_ind, deps), spans, temperatura_decisao=0.0)

    pol_eng = PoliticaSeletivaNLU(
        limiar_confianca=0.0, max_componentes_aceitos=4, acao_fallback="clarificar", limiar_energia=-2.5,
        aplicar_gate_energia=True,
    )
    _, meta_pol_ood = aplicar_politica_seletiva(anot, confianca_cadeia=0.9, politica=pol_eng, energia_max=e_ood)
    assert meta_pol_ood["aceito_seletivo"] is False
    assert meta_pol_ood["motivo_roteamento"] == "energia_ood"

    with pytest.raises(ValueError, match="limiar_energia"):
        PoliticaSeletivaNLU(limiar_energia=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="limiar_energia"):
        PoliticaSeletivaNLU(limiar_energia=float("nan"))

    # Tensores bfloat16 (ex.: autocast AMP em GPUs Ada/G4/L4/A100) nao devem falhar em NumPy
    saidas_bf16 = saidas(bio.to(torch.bfloat16), dec_ind.to(torch.bfloat16), deps.to(torch.bfloat16))
    anot_bf16 = decodificar(EntradaNLU(pergunta="Óbito em SP", historico=[]), tokens, saidas_bf16, LIMIARES)
    assert len(anot_bf16.componentes) == 2
    assert calcular_confianca_saidas(saidas_bf16, spans) > 0.0
    assert calcular_energia_decisoes(saidas_bf16, spans) is not None


def test_gate_energia_desligado_por_padrao_preserva_telemetria_e_servico(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace
    import transformers
    from epidemai.nlu import servico as servico_mod
    from epidemai.nlu.decodificacao_nlu import PoliticaSeletivaNLU, aplicar_politica_seletiva, calcular_energia_decisoes
    from epidemai.nlu.modelo_nlu import ModeloNLU
    from epidemai.nlu.servico import ServicoNLU

    tokens = tokens_de("Óbito em SP")
    spans = [(0, 1), (2, 3)]
    bio = logits_bio([1, 0, 1])
    deps = logits_dependencias([[-10.0, -10.0], [-10.0, -10.0]])
    dec_ind = torch.tensor([[4.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0]])
    dec_ood = torch.tensor([[0.3, 0.25, 0.2, 0.1], [4.0, 0.0, 0.0, 0.0]])
    e_ood = calcular_energia_decisoes(saidas(bio, dec_ood, deps), spans, temperatura_decisao=1.0)
    anot = decodificar(EntradaNLU(pergunta="Óbito em SP", historico=[]), tokens, saidas(bio, dec_ind, deps), LIMIARES)

    pol_default = PoliticaSeletivaNLU(
        limiar_confianca=0.0, max_componentes_aceitos=4, acao_fallback="clarificar", limiar_energia=-2.5
    )
    assert pol_default.aplicar_gate_energia is None
    _, meta_default = aplicar_politica_seletiva(anot, confianca_cadeia=0.9, politica=pol_default, energia_max=e_ood)
    assert meta_default["aceito_seletivo"] is True
    assert meta_default["motivo_roteamento"] == "aceito"
    assert meta_default["energia_max"] == pytest.approx(e_ood)

    _, meta_forca_off = aplicar_politica_seletiva(
        anot, confianca_cadeia=0.9, politica=pol_default, energia_max=e_ood, limiar_energia=-2.5, aplicar_gate_energia=False
    )
    assert meta_forca_off["aceito_seletivo"] is True
    assert meta_forca_off["motivo_roteamento"] == "aceito"

    with pytest.raises(ValueError, match="aplicar_gate_energia"):
        PoliticaSeletivaNLU(aplicar_gate_energia="sim")  # type: ignore[arg-type]

    # ServicoNLU carregando checkpoint com energia_p95_cal/limiar_energia não bloqueia por padrão
    class _DummyEnc(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=8)

        def forward(self, input_ids, attention_mask):
            return (torch.zeros((input_ids.shape[0], input_ids.shape[1], 8)),)

    revisao = "b" * 40
    cfg = {
        "limite": 64, "orcamento_tokens": 128, "versao_contrato": "2.0.0",
        "classes_decisao": ["executar", "clarificar", "fora_escopo", "nao_respondível", "documental"],
        "revisao": revisao, "cabecas_v5": True, "cabecas_v6": True, "usar_crf": True,
    }
    modelo = ModeloNLU(_DummyEnc(), dimensao=8, cabecas_v5=True, cabecas_v6=True, usar_crf=True, versao_contrato="2.0.0")
    ckpt = tmp_path / "cand.pt"
    torch.save({
        "modelo": modelo.state_dict(),
        "config": cfg,
        "limiares": {"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.05},
        "politica_seletiva": {"limiar_confianca": 0.0, "max_componentes_aceitos": 4, "acao_fallback": "clarificar", "limiar_energia": -5.0},
        "energia_p95_cal": -5.0,
    }, ckpt)
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", classmethod(lambda cls, *a, **kw: SimpleNamespace(hidden_size=8)))
    monkeypatch.setattr(transformers.AutoModel, "from_config", classmethod(lambda cls, *a, **kw: _DummyEnc()))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: SimpleNamespace(is_fast=True)))
    monkeypatch.setattr(servico_mod, "preparar_entrada", lambda entrada, tok, **kw: tokens_de(entrada.pergunta))
    monkeypatch.setattr(
        servico_mod,
        "inferir_preparado",
        lambda modelo, entrada, toks, lim, **kw: (anot, {"bio": bio, "decisoes": dec_ood, "dependencias": deps}, spans),
    )

    srv_padrao = ServicoNLU(checkpoint=ckpt, base="dummy", revisao=revisao, config=cfg, sha256_checkpoint=sha)
    assert srv_padrao._politica.aplicar_gate_energia is None
    res_padrao = srv_padrao.predizer("Óbito em SP", [], data_referencia="2026-12-07")
    assert res_padrao.seletiva["aceito_seletivo"] is True
    assert res_padrao.seletiva["energia_max"] == pytest.approx(e_ood)

    srv_ativo = ServicoNLU(
        checkpoint=ckpt, base="dummy", revisao=revisao, config={**cfg, "aplicar_gate_energia": True}, sha256_checkpoint=sha
    )
    res_ativo = srv_ativo.predizer("Óbito em SP", [], data_referencia="2026-12-07")
    assert res_ativo.seletiva["aceito_seletivo"] is False
    assert res_ativo.seletiva["motivo_roteamento"] == "energia_ood"

    # Sem poda transitiva por padrão em decodificar preserva c2->c0 em elipse divergente (<0.88)
    p_div = "Busque A depois B depois C"
    tok_div = tokens_de(p_div)
    bio_div = logits_bio([1, 2, 0, 1, 0, 1])
    dec_div = logits_decisoes([0, 0, 0])
    logit_070 = math.log(0.70 / 0.30)
    logit_095 = math.log(0.95 / 0.05)
    deps_div = logits_dependencias([
        [-10.0, -10.0, -10.0],
        [logit_095, -10.0, -10.0],
        [logit_070, logit_070, -10.0],
    ])
    padrao_div = decodificar(
        EntradaNLU(pergunta=p_div, historico=[]),
        tok_div,
        saidas(bio_div, dec_div, deps_div),
        LIMIARES,
        decodificacao_dag=True,
        absorver_spans_ponte=True,
    )
    assert padrao_div.componentes[2].depende_de == ["c0", "c1"]

    com_poda_div = decodificar(
        EntradaNLU(pergunta=p_div, historico=[]),
        tok_div,
        saidas(bio_div, dec_div, deps_div),
        LIMIARES,
        decodificacao_dag=True,
        absorver_spans_ponte=True,
        podar_transitivas_fracas=True,
    )
    assert com_poda_div.componentes[2].depende_de == ["c1"]
