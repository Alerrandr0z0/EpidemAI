"""Contratos da unidade amostral para cenários sintéticos."""

import json
import itertools
import math
from pathlib import Path

import pytest

from experiments.dataset_analitico.populacao_nlu import (
    avaliar_amostra_finita,
    dimensionar_avaliacao,
    intervalo_recall_finito,
    sortear_familias,
    validar_populacao,
)


def catalogo_exemplo():
    return {
        "desenho": "estratificado_srs_sem_reposicao",
        "status": "confirmatorio_pre_registrado",
        "familias": [
            {
                "chave_semantica": f"{decisao}-{i}",
                "fonte": "documento-secao-1",
                "decisao_indice": decisao,
                "elegivel": True,
                "particao": "avaliacao",
                "variantes": ["primeira", "segunda"],
            }
            for decisao in ("executar", "clarificar", "fora_escopo", "nao_respondível")
            for i in range(4)
        ],
    }


def test_parafrases_contam_uma_familia():
    catalogo = {
        "familias": [
            {"chave_semantica": "contagem-por-municipio", "variantes": ["A", "B"]},
            {"chave_semantica": "contagem-por-municipio", "variantes": ["C"]},
        ]
    }
    with pytest.raises(ValueError, match="família duplicada"):
        validar_populacao(catalogo)


def test_catalogo_nao_aceita_chave_vazia():
    with pytest.raises(ValueError, match="chave semântica"):
        validar_populacao({"familias": [{"chave_semantica": "  "}]})


def test_familia_sem_proveniencia_nao_e_populacao_valida():
    with pytest.raises(ValueError, match="fonte"):
        validar_populacao({"familias": [{"chave_semantica": "contagem"}]})


def test_sorteio_reproduzivel_sem_erro_modelo():
    catalogo = catalogo_exemplo()
    plano = dimensionar_avaliacao(catalogo)
    primeiro = sortear_familias(catalogo, plano, semente=42)
    assert primeiro == sortear_familias(catalogo, plano, semente=42)
    assert len(primeiro) == 16
    assert len({item["chave_semantica"] for item in primeiro}) == 16
    assert all(item["probabilidade_selecao"] == 1.0 for item in primeiro)


def test_sorteio_rejeita_catalogo_alterado_apos_dimensionamento():
    catalogo = catalogo_exemplo()
    plano = dimensionar_avaliacao(catalogo)
    catalogo["familias"][0]["fonte"] = "outra-fonte"
    with pytest.raises(ValueError, match="catálogo alterado"):
        sortear_familias(catalogo, plano, semente=42)


def test_sorteio_rejeita_tamanho_alterado_apos_dimensionamento():
    catalogo = catalogo_exemplo()
    plano = dimensionar_avaliacao(catalogo)
    plano["n_por_decisao"]["executar"] = 2
    with pytest.raises(ValueError, match="dimensionamento"):
        sortear_familias(catalogo, plano, semente=42)


def test_sorteio_parcial_registra_probabilidade_de_inclusao():
    catalogo = catalogo_exemplo()
    catalogo["familias"] = [
        {"chave_semantica": f"{decisao}-{i}", "fonte": "documento",
         "decisao_indice": decisao, "elegivel": True, "particao": "avaliacao"}
        for decisao in ("executar", "clarificar", "fora_escopo", "nao_respondível")
        for i in range(30)
    ]
    plano = dimensionar_avaliacao(catalogo, margem=0.4, alpha=0.5)
    amostra = sortear_familias(catalogo, plano, semente=42)
    assert plano["n_por_decisao"]["executar"] == 7
    assert len(amostra) == 28
    assert all(familia["probabilidade_selecao"] == 7 / 30 for familia in amostra)
    assert len({familia["chave_semantica"] for familia in amostra}) == 28


def test_avaliacao_finita_exige_todas_as_familias_sorteadas():
    catalogo = catalogo_exemplo()
    plano = dimensionar_avaliacao(catalogo)
    sorteadas = sortear_familias(catalogo, plano, semente=42)
    registros = [
        {"chave_semantica": f["chave_semantica"],
         "decisao_ouro": f["decisao_indice"], "acerto": False}
        for f in sorteadas
    ]
    registros[0]["acerto"] = True
    relatorio = avaliar_amostra_finita(catalogo, plano, registros, semente=42)
    assert relatorio["decisoes"]["executar"]["acertos"] == 1
    assert relatorio["decisoes"]["executar"]["total"] == 4
    assert relatorio["decisoes"]["executar"]["intervalo"] == (0.25, 0.25)
    with pytest.raises(ValueError, match="amostra"):
        avaliar_amostra_finita(catalogo, plano, registros[:-1], semente=42)
    with pytest.raises(ValueError, match="amostra"):
        avaliar_amostra_finita(catalogo, plano, registros + [registros[0]], semente=42)


def test_avaliacao_finita_nao_realoca_classe_ou_inventa_acerto():
    catalogo = catalogo_exemplo()
    plano = dimensionar_avaliacao(catalogo)
    registros = [
        {"chave_semantica": f["chave_semantica"],
         "decisao_ouro": f["decisao_indice"], "acerto": False}
        for f in sortear_familias(catalogo, plano, semente=42)
    ]
    registros[0]["decisao_ouro"] = "clarificar"
    with pytest.raises(ValueError, match="classe"):
        avaliar_amostra_finita(catalogo, plano, registros, semente=42)
    registros[0]["decisao_ouro"] = "executar"
    registros[0]["acerto"] = 1
    with pytest.raises(ValueError, match="acerto"):
        avaliar_amostra_finita(catalogo, plano, registros, semente=42)


def test_dimensionamento_depende_do_desenho():
    catalogo = catalogo_exemplo()
    resultado = dimensionar_avaliacao(catalogo)
    assert resultado["n_por_decisao"] == {
        decisao: 4 for decisao in ("executar", "clarificar", "fora_escopo", "nao_respondível")
    }
    catalogo["desenho"] = "iid"
    with pytest.raises(ValueError, match="desenho"):
        dimensionar_avaliacao(catalogo)
    catalogo["desenho"] = "estratificado_srs_sem_reposicao"
    catalogo["familias"][0]["peso"] = 2
    with pytest.raises(ValueError, match="peso"):
        dimensionar_avaliacao(catalogo)


def test_intervalo_finito_tem_cobertura_conservadora_e_censo_exato():
    inferior, superior = intervalo_recall_finito(500, 1000, 2000)
    assert inferior == pytest.approx(0.464361, abs=0.00001)
    assert superior == pytest.approx(0.535639, abs=0.00001)
    assert intervalo_recall_finito(3, 4, 4) == (0.75, 0.75)
    with pytest.raises(ValueError):
        intervalo_recall_finito(5, 4, 4)


def test_dimensionamento_com_amostra_parcial():
    catalogo = catalogo_exemplo()
    catalogo["familias"] = [
        {"chave_semantica": f"{d}-{i}", "fonte": "documento",
         "decisao_indice": d, "elegivel": True, "particao": "avaliacao"}
        for d in ("executar", "clarificar", "fora_escopo", "nao_respondível")
        for i in range(2000)
    ]
    assert set(dimensionar_avaliacao(catalogo)["n_por_decisao"].values()) == {674}


def test_catalogo_documental_preliminar_nao_e_reserva_confirmatoria():
    caminho = Path("data/dataset_analitico/nlu_unificado/v1/populacao.json")
    catalogo = json.loads(caminho.read_text(encoding="utf-8"))
    validar_populacao(catalogo)
    assert catalogo["status"] == "exploratorio_nao_confirmatorio"
    assert {f["decisao_indice"] for f in catalogo["familias"] if f["elegivel"]} == {
        "executar", "clarificar", "fora_escopo", "nao_respondível"
    }
    assert all(f["particao"] == "piloto" for f in catalogo["familias"])
    with pytest.raises(ValueError, match="exploratório"):
        dimensionar_avaliacao(catalogo)


def test_catalogo_exploratorio_nao_vira_reserva_por_mudanca_de_particao():
    catalogo = catalogo_exemplo()
    catalogo["status"] = "exploratorio_nao_confirmatorio"
    with pytest.raises(ValueError, match="exploratório"):
        dimensionar_avaliacao(catalogo)


@pytest.mark.parametrize("status", [None, "rascunho", "confirmatorio", ""])
def test_dimensionamento_exige_status_de_preregistro_explicito(status):
    catalogo = catalogo_exemplo()
    if status is None:
        catalogo.pop("status")
    else:
        catalogo["status"] = status
    with pytest.raises(ValueError, match="pré-registro"):
        dimensionar_avaliacao(catalogo)


def test_intervalos_finitos_cobrem_todas_as_populacoes_pequenas():
    # A cobertura é calculada exatamente sobre todas as combinações SRS,
    # sem recorrer à fórmula da implementação como oráculo.
    N, n, alpha = 8, 3, 0.4
    amostras = list(itertools.combinations(range(N), n))
    for total_acertos in range(N + 1):
        verdadeiro = total_acertos / N
        falhas = 0
        for amostra in amostras:
            acertos = sum(i < total_acertos for i in amostra)
            inferior, superior = intervalo_recall_finito(acertos, n, N, alpha=alpha)
            falhas += not inferior <= verdadeiro <= superior
        assert falhas / math.comb(N, n) <= alpha / 4
