import math

import pytest
import torch

from experiments.dataset_analitico.contrato_nlu_unificado import EntradaNLU
from experiments.dataset_analitico.decodificacao_nlu import (
    LimiaresNLU,
    decodificar,
    para_pedido_misto,
)
from experiments.dataset_analitico.resolucao_mista import resolver_pedido
from experiments.dataset_analitico.tokens_nlu import preparar_entrada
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
    from experiments.dataset_analitico.decodificacao_nlu import calcular_confianca_saidas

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
