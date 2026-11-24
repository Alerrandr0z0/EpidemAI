"""Testes unitários de cobertura estrutural, aridade e balanceamento v7 (K5)."""

from __future__ import annotations

import pytest

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho
from experiments.dataset_analitico.corpus.cobertura import (
    auditar_cobertura_corpus_v7,
    resumir_cobertura_v7,
    validar_cobertura_v7,
)
from experiments.dataset_analitico.corpus.particoes import ORIGEM_LEGADO_MIGRADO_K5, PAPEIS_V7


def _comp(id_: str, pergunta: str, parte: str, decisao: str = "executar", deps: list[str] | None = None) -> ComponenteNLU:
    ini = pergunta.index(parte)
    return ComponenteNLU(
        id=id_,
        trecho=Trecho(fonte="pergunta", inicio=ini, fim=ini + len(parte), texto=parte),
        decisao=decisao,
        depende_de=deps or [],
    )


def _exemplo_convergente(id_: str, fam: str, prefixo: str) -> AnotacaoNLU:
    p = f"{prefixo} casos sp e obitos sp gere taxa"
    return AnotacaoNLU(
        versao="2.0.0",
        id=id_,
        familia_id=fam,
        entrada=EntradaNLU(pergunta=p, historico=[]),
        componentes=[
            _comp("c0", p, f"{prefixo} casos sp"),
            _comp("c1", p, "obitos sp"),
            _comp("c2", p, "gere taxa", deps=["c0", "c1"]),
        ],
        esclarecimento=None,
    )


def _exemplo_divergente(id_: str, fam: str, prefixo: str) -> AnotacaoNLU:
    p = f"{prefixo} srag sp compare rj e liste mg"
    return AnotacaoNLU(
        versao="2.0.0",
        id=id_,
        familia_id=fam,
        entrada=EntradaNLU(pergunta=p, historico=[]),
        componentes=[
            _comp("c0", p, f"{prefixo} srag sp"),
            _comp("c1", p, "compare rj", deps=["c0"]),
            _comp("c2", p, "liste mg", deps=["c0"]),
        ],
        esclarecimento=None,
    )


def _exemplo_reverso_convergente(id_: str, fam: str, prefixo: str) -> AnotacaoNLU:
    p = f"{prefixo} taxa sp de casos sp e obitos sp"
    return AnotacaoNLU(
        versao="2.0.0",
        id=id_,
        familia_id=fam,
        entrada=EntradaNLU(pergunta=p, historico=[]),
        componentes=[
            _comp("c0", p, f"{prefixo} taxa sp", deps=["c1", "c2"]),
            _comp("c1", p, "casos sp"),
            _comp("c2", p, "obitos sp"),
        ],
        esclarecimento=None,
    )


def _lote_e_prov_balanceados() -> tuple[dict[str, list[AnotacaoNLU]], dict[str, dict], dict]:
    anotacoes: dict[str, list[AnotacaoNLU]] = {}
    proveniencias: dict[str, dict] = {}
    spec_papel = {
        "total": 2,
        "representaveis": 2,
        "globais": 0,
        "por_decisao": {"executar": 2, "esclarecer": 0, "recusar": 0, "fora_escopo": 0, "documental": 0},
        "por_componentes_representaveis": {"3": 2},
        "min_convergentes": 1,
        "min_divergentes": 1,
        "max_proporcao_arestas_reversas": 0.15,
    }
    desenho = {"versao": "2.0.0", "particoes_planejadas": {p: spec_papel for p in PAPEIS_V7}}

    for idx, papel in enumerate(PAPEIS_V7):
        a_conv = _exemplo_convergente(f"{papel}-conv", f"fam-{papel}-conv", f"p{idx}a")
        a_div = _exemplo_divergente(f"{papel}-div", f"fam-{papel}-div", f"p{idx}b")
        anotacoes[papel] = [a_conv, a_div]
        if papel == "treino":
            proveniencias[a_conv.id] = {
                "id": a_conv.id,
                "familia_id": a_conv.familia_id,
                "origem": ORIGEM_LEGADO_MIGRADO_K5,
                "raiz_id": None,
                "template_id": None,
                "evidencia_legado": {"arquivo": "v6/treino.jsonl", "sha256": "a" * 64, "anotacao_k4_sha256": "b" * 64},
            }
        else:
            proveniencias[a_conv.id] = {
                "id": a_conv.id,
                "familia_id": a_conv.familia_id,
                "origem": "v7_sintese",
                "raiz_id": f"rz-{papel}-conv",
                "template_id": "tpl-conv",
                "evidencia_revisao": {"autor": "a1", "revisor": "r1"},
            }
        proveniencias[a_div.id] = {
            "id": a_div.id,
            "familia_id": a_div.familia_id,
            "origem": "v7_sintese",
            "raiz_id": f"rz-{papel}-div",
            "template_id": "tpl-div",
            "evidencia_revisao": {"autor": "a1", "revisor": "r1"},
        }
    return anotacoes, proveniencias, desenho


def test_auditoria_cobertura_aceita_quatro_particoes_e_legado_sem_raiz():
    anotacoes, proveniencias, desenho = _lote_e_prov_balanceados()
    resumo = auditar_cobertura_corpus_v7(anotacoes, proveniencias=proveniencias, desenho=desenho)
    assert resumo["atende_criterios"] is True
    assert resumo["por_papel"]["treino"]["proveniencia"]["legado_sem_raiz"] == 1
    assert resumo["por_papel"]["dev_calibracao"]["verificacoes"]["min_convergentes"]["observado"] == 1


def test_auditoria_rejeita_baixo_convergente_ou_excesso_arestas_reversas_em_dev_calibracao():
    anotacoes, proveniencias, desenho = _lote_e_prov_balanceados()
    a_extra = _exemplo_divergente("dev_calibracao-conv", "fam-dev_calibracao-conv", "p2a_sub")
    anotacoes["dev_calibracao"][0] = a_extra
    with pytest.raises(ValueError, match="dev_calibracao.convergente=0"):
        auditar_cobertura_corpus_v7(anotacoes, proveniencias=proveniencias, desenho=desenho)

    anotacoes, proveniencias, desenho = _lote_e_prov_balanceados()
    anotacoes["dev_calibracao"][0] = _exemplo_reverso_convergente(
        "dev_calibracao-conv", "fam-dev_calibracao-conv", "p2a_rev"
    )
    with pytest.raises(ValueError, match="dev_calibracao.proporcao_arestas_reversas"):
        auditar_cobertura_corpus_v7(anotacoes, proveniencias=proveniencias, desenho=desenho)


def test_resumir_cobertura_rejeita_aridade_errada_em_holdout_e_globais_nao_zero():
    anotacoes, proveniencias, desenho = _lote_e_prov_balanceados()
    rel = {
        "distribuicoes": {
            p: {
                "total": 2,
                "representaveis": 2,
                "globais": 1 if p == "holdout_externo" else 0,
                "decisoes": {"executar": 2, "esclarecer": 0, "recusar": 0, "fora_escopo": 0, "documental": 0},
                "por_componentes_representaveis": {"1": 2} if p == "holdout_externo" else {"3": 2},
                "topologias": {"convergente": 1, "divergente": 1},
                "proporcao_arestas_reversas": 0.0,
            }
            for p in PAPEIS_V7
        },
        "proveniencia": {},
    }
    resumo = resumir_cobertura_v7(rel, desenho)
    assert resumo["atende_criterios"] is False
    assert any("holdout_externo.globais=1" in e for e in resumo["erros"])
    assert any("holdout_externo.por_componentes_representaveis[3]=0" in e for e in resumo["erros"])
    with pytest.raises(ValueError, match="holdout_externo"):
        validar_cobertura_v7(rel, desenho)
