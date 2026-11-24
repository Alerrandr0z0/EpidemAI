"""Testes de construção determinística, invariância de bordas e cotas E0.2 para corpus v7."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.dataset_analitico.corpus.construtor import construir_corpus_v7


def test_construir_corpus_v7_satisfaz_cotas_e_validadores_e02(tmp_path):
    raiz = Path(__file__).resolve().parent.parent
    rel = construir_corpus_v7(
        tmp_path,
        v6_treino_path=raiz / "data/dataset_analitico/nlu_unificado/v6/treino.jsonl",
        auditoria_migracao_path=raiz / "data/dataset_analitico/nlu_unificado/v7/auditoria_migracao_v6.json",
        desenho_path=raiz / "data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json",
        semente=42,
        validar_tokenizador=False,
    )
    assert rel["cobertura"]["atende_criterios"] is True
    assert rel["distribuicoes"]["treino"]["total"] == 4000
    assert rel["distribuicoes"]["dev_interno"]["total"] == 150
    assert rel["distribuicoes"]["dev_calibracao"]["total"] == 150
    assert rel["distribuicoes"]["holdout_externo"]["total"] == 150

    for papel in ("treino", "dev_interno", "dev_calibracao", "holdout_externo"):
        assert rel["distribuicoes"][papel]["globais"] == 0
        assert (tmp_path / f"manifesto_{papel}.json").is_file()
    assert rel["distribuicoes"]["treino"]["raizes"] >= 1000
    assert json.loads((tmp_path / "proveniencia.json").read_text(encoding="utf-8"))


def test_construir_corpus_v7_sem_vazamento_de_esqueletos_e_alta_diversidade(tmp_path):
    from collections import Counter
    from itertools import combinations
    from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU
    from experiments.dataset_analitico.corpus.registros import extrair_esqueleto_estrutural

    raiz = Path(__file__).resolve().parent.parent
    construir_corpus_v7(
        tmp_path,
        v6_treino_path=raiz / "data/dataset_analitico/nlu_unificado/v6/treino.jsonl",
        auditoria_migracao_path=raiz / "data/dataset_analitico/nlu_unificado/v7/auditoria_migracao_v6.json",
        desenho_path=raiz / "data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json",
        semente=42,
        validar_tokenizador=False,
    )
    provs = {p["id"]: p for p in json.loads((tmp_path / "proveniencia.json").read_text(encoding="utf-8"))}

    esqueletos_perg: dict[str, set[str]] = {}
    esqueletos_clausulas: dict[str, set[str]] = {}
    diversidade_c0: dict[str, dict[str, set[str]]] = {}
    freq_dep: dict[str, Counter[str]] = {}

    for papel in ("treino", "dev_interno", "dev_calibracao", "holdout_externo"):
        linhas = (tmp_path / f"{papel}.jsonl").read_text(encoding="utf-8").splitlines()
        anots = [AnotacaoNLU.model_validate_json(l) for l in linhas if l.strip()]
        sint = [a for a in anots if provs[a.id]["origem"] == "v7_sintese"]

        es_p: set[str] = set()
        es_c: set[str] = set()
        div_dec: dict[str, set[str]] = {}
        c_dep: Counter[str] = Counter()

        for a in sint:
            es_p.add(extrair_esqueleto_estrutural(a.entrada.pergunta, papel))
            ords = sorted(a.componentes, key=lambda c: c.trecho.inicio)
            div_dec.setdefault(ords[0].decisao, set()).add(extrair_esqueleto_estrutural(ords[0].trecho.texto, papel))
            for comp in ords:
                sk = extrair_esqueleto_estrutural(comp.trecho.texto, papel)
                es_c.add(sk)
                if comp.depende_de:
                    c_dep[sk] += 1

        esqueletos_perg[papel] = es_p
        esqueletos_clausulas[papel] = es_c
        diversidade_c0[papel] = div_dec
        freq_dep[papel] = c_dep

    # 0% de vazamento de esqueletos de perguntas nem de cláusulas entre quaisquer partições.
    for a, b in combinations(("treino", "dev_interno", "dev_calibracao", "holdout_externo"), 2):
        assert not (esqueletos_perg[a] & esqueletos_perg[b])
        assert not (esqueletos_clausulas[a] & esqueletos_clausulas[b])

    # Alta diversidade por decisão em treino e avaliação; nenhuma dependente domina > 20%.
    for dec, conj in diversidade_c0["treino"].items():
        if dec != "executar":  # executar no treino vem 100% do legado v6
            assert len(conj) >= 6, f"baixa diversidade em treino/{dec}: {len(conj)}"
    for papel in ("dev_interno", "dev_calibracao", "holdout_externo"):
        for dec, conj in diversidade_c0[papel].items():
            assert len(conj) >= 5, f"baixa diversidade em {papel}/{dec}: {len(conj)}"
        tot_dep = sum(freq_dep[papel].values())
        if tot_dep:
            _, max_cnt = freq_dep[papel].most_common(1)[0]
            assert (max_cnt / tot_dep) <= 0.20, f"cláusula dependente dominante em {papel}: {max_cnt}/{tot_dep}"
