"""Testes da Fase 0 do ADR-007 (contrato experimental, MILP, partições NFC/DAG, cobertura e descontaminação)."""

from __future__ import annotations

import json
import os
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from dataset_analitico.corpus.auditoria_vazamento import (
    calcular_ic_wilson_95,
    calcular_metricas_diversidade_v7,
    descontaminar_particoes_v7,
    executar_shortcut_probe,
    extrair_aberturas_proibidas,
    mascarar_esqueleto_sintatico,
)
from dataset_analitico.corpus.cobertura import validar_cobertura_v7
from dataset_analitico.corpus.particoes import (
    PAPEIS_V7,
    validar_corpus_v7,
    validar_particoes_v7,
)
from dataset_analitico.corpus.desenho import (
    DECISOES_K5,
    DesenhoExperimentalV7,
    carregar_e_validar_desenho,
    derivar_tabela_viabilidade_3d,
    resolver_plano_testemunha_papel,
    verificar_plano_testemunha_papel,
)
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho


def _fazer_anotacao(
    item_id: str,
    familia_id: str,
    pergunta: str,
    decisao: str = "executar",
    *,
    num_comps: int = 1,
    deps_custom: list[list[str]] | None = None,
    historico: list[str] | None = None,
    preambulo: str = "",
) -> AnotacaoNLU:
    prefixo = preambulo if preambulo else ""
    segmentos = [f"{pergunta} parte {i}" for i in range(num_comps)]
    corpo = " e ".join(segmentos)
    texto_completo = unicodedata.normalize("NFC", f"{prefixo}{corpo}")
    comps: list[ComponenteNLU] = []
    pos = len(unicodedata.normalize("NFC", prefixo))
    for i, seg in enumerate(segmentos):
        seg_nfc = unicodedata.normalize("NFC", seg)
        deps = deps_custom[i] if deps_custom is not None else ([] if i == 0 else [f"c{i - 1}"])
        comps.append(
            ComponenteNLU(
                id=f"c{i}",
                trecho=Trecho(fonte="pergunta", inicio=pos, fim=pos + len(seg_nfc), texto=seg_nfc),
                decisao=decisao,
                depende_de=deps,
            ),
        )
        pos += len(seg_nfc) + 3
    return AnotacaoNLU(
        versao="2.0.0",
        id=item_id,
        familia_id=familia_id,
        entrada=EntradaNLU(pergunta=texto_completo, historico=[unicodedata.normalize("NFC", h) for h in (historico or [])]),
        componentes=comps,
        esclarecimento=None,
    )


def _prov_nativa(item_id: str, familia_id: str, raiz_id: str, template_id: str, origem_dado: str = "v7_sintese_manual") -> dict:
    return {
        "id": item_id,
        "familia_id": familia_id,
        "origem": "sintetico_v7",
        "raiz_id": raiz_id,
        "template_id": template_id,
        "origem_dado": origem_dado,
        "metodo_validacao": "nli_cruzado_local",
        "revisao_humana": False,
        "evidencia_revisao": {"autor": "gerador_a", "revisor": "juiz_local_bc"},
    }


def _corpus_base_minimo() -> tuple[dict[str, list[AnotacaoNLU]], dict[str, dict]]:
    anots: dict[str, list[AnotacaoNLU]] = {p: [] for p in PAPEIS_V7}
    provs: dict[str, dict] = {}
    for p in PAPEIS_V7:
        for i, dec in enumerate(DECISOES_K5):
            iid = f"{p}_{i}"
            fid = f"fam_{p}_{i}"
            anot = _fazer_anotacao(iid, fid, f"Pergunta {p} {i}", decisao=dec, num_comps=(i % 3) + 1)
            anots[p].append(anot)
            provs[iid] = _prov_nativa(iid, fid, f"raiz_{p}_{i}", f"tpl_{p}_{i % 2}")
    return anots, provs


def test_schema_desenho_e_milp_3d_estoque_zero_e_restrito() -> None:
    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    tabela = derivar_tabela_viabilidade_3d()
    assert tabela == {
        1: ("unico",),
        2: ("independente", "linear"),
        3: ("independente", "linear", "convergente", "divergente", "misto"),
        4: ("independente", "linear", "convergente", "divergente", "misto"),
    }

    with pytest.raises(Exception):
        DesenhoExperimentalV7.model_validate({**desenho.model_dump(), "campo_desconhecido": 123})

    for nome, spec in desenho.particoes_planejadas.items():
        plano = resolver_plano_testemunha_papel(nome, spec, desenho, estoque_v6_por_celula={})
        verificar_plano_testemunha_papel(plano, spec, estoque_v6_por_celula={}, permite_legado=False)

    estoque_parcial = {("executar", 1, "unico"): 60, ("clarificar", 2, "linear"): 40}
    plano_treino = resolver_plano_testemunha_papel(
        "treino", desenho.particoes_planejadas["treino"], desenho, estoque_v6_por_celula=estoque_parcial,
    )
    verificar_plano_testemunha_papel(plano_treino, desenho.particoes_planejadas["treino"], estoque_v6_por_celula=estoque_parcial)
    cel_exec_1 = next(a for a in plano_treino["alocacoes"] if a["decisao"] == "executar" and a["aridade"] == 1)
    assert 1 <= cel_exec_1["v6_legado"] <= 60
    assert cel_exec_1["v7_sintese"] >= 1

    plano_invalido = {
        **plano_treino,
        "alocacoes": [*plano_treino["alocacoes"], {"decisao": "executar", "aridade": 2, "topologia": "misto", "v6_legado": 0, "v7_sintese": 1, "total": 1}],
    }
    with pytest.raises(ValueError, match="celula impossivel"):
        verificar_plano_testemunha_papel(
            plano_invalido,
            desenho.particoes_planejadas["treino"],
            estoque_v6_por_celula=estoque_parcial,
        )


def test_particoes_rejeita_nfd_ciclo_dep_ausente_duplicata_e_hardlink(tmp_path: Path) -> None:
    anots, provs = _corpus_base_minimo()
    rel = validar_corpus_v7(anots, proveniencias=provs)
    assert "executar|1|unico" in rel["distribuicoes"]["treino"]["celulas_3d"]

    # NFD (decomposed accent) rejected
    anots_nfd, provs_nfd = _corpus_base_minimo()
    texto_nfd = unicodedata.normalize("NFD", "Óbitos por SRAG em São Paulo")
    anots_nfd["treino"][0] = AnotacaoNLU(
        versao="2.0.0",
        id="treino_0",
        familia_id="fam_treino_0",
        entrada=EntradaNLU(pergunta=texto_nfd, historico=[]),
        componentes=[ComponenteNLU(id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=len(texto_nfd), texto=texto_nfd), decisao="executar", depende_de=[])],
        esclarecimento=None,
    )
    with pytest.raises(ValueError, match="Unicode NFC"):
        validar_corpus_v7(anots_nfd, proveniencias=provs_nfd)

    # DAG cycle rejected before pos[dep] (constructed bypassing Pydantic to test particoes validator)
    anots_ciclo, provs_ciclo = _corpus_base_minimo()
    base_c = _fazer_anotacao("treino_1", "fam_treino_1", "C", decisao="clarificar", num_comps=2, deps_custom=[[], ["c0"]])
    comps_ciclo = [
        ComponenteNLU.model_construct(**{**base_c.componentes[0].model_dump(), "trecho": base_c.componentes[0].trecho, "depende_de": ["c1"]}),
        base_c.componentes[1],
    ]
    anots_ciclo["treino"][1] = AnotacaoNLU.model_construct(
        versao="2.0.0", id="treino_1", familia_id="fam_treino_1",
        entrada=base_c.entrada, componentes=comps_ciclo, esclarecimento=None,
    )
    with pytest.raises(ValueError, match="ciclo"):
        validar_corpus_v7(anots_ciclo, proveniencias=provs_ciclo)

    # Missing dep ID rejected
    anots_dep, provs_dep = _corpus_base_minimo()
    comps_dep = [
        base_c.componentes[0],
        ComponenteNLU.model_construct(**{**base_c.componentes[1].model_dump(), "trecho": base_c.componentes[1].trecho, "depende_de": ["c99"]}),
    ]
    anots_dep["treino"][1] = AnotacaoNLU.model_construct(
        versao="2.0.0", id="treino_1", familia_id="fam_treino_1",
        entrada=base_c.entrada, componentes=comps_dep, esclarecimento=None,
    )
    with pytest.raises(ValueError, match="dependência inválida"):
        validar_corpus_v7(anots_dep, proveniencias=provs_dep)

    # Superficial intra-partition duplicate rejected
    anots_dup, provs_dup = _corpus_base_minimo()
    dup = _fazer_anotacao("treino_extra", "fam_treino_extra", "P", decisao="executar", num_comps=1)
    anots_dup["treino"][0] = _fazer_anotacao("treino_0", "fam_treino_0", "P", decisao="executar", num_comps=1)
    anots_dup["treino"].append(AnotacaoNLU.model_validate({**dup.model_dump(), "entrada": anots_dup["treino"][0].entrada.model_dump(), "componentes": anots_dup["treino"][0].componentes}))
    provs_dup["treino_extra"] = _prov_nativa("treino_extra", "fam_treino_extra", "raiz_extra", "tpl_extra")
    with pytest.raises(ValueError, match="entrada superficial duplicada"):
        validar_corpus_v7(anots_dup, proveniencias=provs_dup)

    # Orthogonal provenance invalid value rejected
    anots_prov, provs_bad = _corpus_base_minimo()
    provs_bad["treino_0"]["origem_dado"] = "origem_inventada"
    with pytest.raises(ValueError, match="origem_dado"):
        validar_corpus_v7(anots_prov, proveniencias=provs_bad)

    # Hardlink rejected unless permitir_hardlinks=True
    arq_orig = tmp_path / "treino.jsonl"
    arq_orig.write_text(anots["treino"][0].model_dump_json() + "\n", encoding="utf-8")
    arq_link = tmp_path / "treino_hardlink.jsonl"
    os.link(arq_orig, arq_link)
    manifestos = {}
    for p in PAPEIS_V7:
        caminho_jsonl = arq_link if p == "treino" else (tmp_path / f"{p}.jsonl")
        if p != "treino":
            caminho_jsonl.write_text(anots[p][0].model_dump_json() + "\n", encoding="utf-8")
        sha_jsonl = __import__("hashlib").sha256(caminho_jsonl.read_bytes()).hexdigest()
        man_path = tmp_path / f"man_{p}.json"
        man_path.write_text(
            json.dumps(
                {
                    "arquivos": [
                        {
                            "papel": p,
                            "caminho": caminho_jsonl.name,
                            "sha256": sha_jsonl,
                            "ids": [anots[p][0].id],
                            "familias": [anots[p][0].familia_id],
                        },
                    ],
                },
            ),
            encoding="utf-8",
        )
        manifestos[p] = man_path
    provs_sub = {anots[p][0].id: provs[anots[p][0].id] for p in PAPEIS_V7}
    with pytest.raises(ValueError, match="não regular"):
        validar_particoes_v7(tmp_path, manifestos=manifestos, proveniencias=provs_sub)


def test_cobertura_valida_pisos_avisos_e_cramers_v() -> None:
    anots, provs = _corpus_base_minimo()
    rel = validar_corpus_v7(anots, proveniencias=provs)
    desenho_ok = {
        "versao": "2.0.0",
        "particoes_planejadas": {p: {"total": 5, "representaveis": 5, "globais": 0} for p in PAPEIS_V7},
        "pisos_familias_reportaveis": {p: {"por_decisao": 1, "por_aridade": 1} for p in PAPEIS_V7},
        "politica_superficie": {"cramers_v_max": 0.15},
    }
    resumo = validar_cobertura_v7(rel, desenho_ok)
    assert resumo["atende_criterios"] is True
    assert any("aviso_amostra_pequena" in a for a in resumo["avisos_amostra_pequena"])

    # Force high Cramér's V on preambulo (only decision 0 uses preambulo; add multiple distinct items)
    anots_bias: dict[str, list[AnotacaoNLU]] = {p: [] for p in PAPEIS_V7}
    provs_bias: dict[str, dict] = {}
    for p in PAPEIS_V7:
        for k in range(10):
            dec = "executar" if k < 5 else "documental"
            pre = "Por favor, " if dec == "executar" else ""
            iid = f"{p}_b_{k}"
            fid = f"fam_{p}_b_{k}"
            anots_bias[p].append(_fazer_anotacao(iid, fid, f"Q {p} {k}", decisao=dec, num_comps=1, preambulo=pre))
            provs_bias[iid] = _prov_nativa(iid, fid, f"r_{p}_{k}", f"t_{p}_{k}", origem_dado=("v6_legado" if dec == "executar" else "v7_sintese_manual"))
    rel_bias = validar_corpus_v7(anots_bias, proveniencias=provs_bias)
    with pytest.raises(ValueError, match="cramers_v"):
        validar_cobertura_v7(rel_bias, {"versao": "2.0.0", "particoes_planejadas": {p: {"total": 10} for p in PAPEIS_V7}, "politica_superficie": {"cramers_v_max": 0.15}})


def test_auditoria_vazamento_wilson_mascara_probe_e_descontaminacao() -> None:
    inf, sup = calcular_ic_wilson_95(4, 100)
    assert 0.01 < inf < 0.04 < sup < 0.11
    with pytest.raises(ValueError):
        calcular_ic_wilson_95(0, 0)

    esq1 = mascarar_esqueleto_sintatico("Quantos óbitos por SRAG em SP em 2024 entre idosos?")
    esq2 = mascarar_esqueleto_sintatico("Quantos óbitos por COVID-19 em RJ em 2023 entre idosos?")
    assert esq1 == esq2

    # Shortcut Probe catches obvious surface + hypothesis leak vs clean balanced set
    viesados = []
    for k in range(20):
        dec = "executar" if k < 10 else "clarificar"
        prefixo = "Olá tudo bem com você hoje amigo, " if dec == "executar" else ""
        viesados.append(_fazer_anotacao(f"s_{k}", f"fs_{k}", "Q", decisao=dec, num_comps=1, preambulo=prefixo))
    res_bias = executar_shortcut_probe(viesados, decisao_chance=0.5, margem=0.1)
    assert res_bias["aprovado"] is False

    # Clean orthogonal embedder test for decontamination + blind holdout reporting + 2-pass cap
    anots, _ = _corpus_base_minimo()
    segredo_holdout = "TEXTO SECRETO HOLDOUT EXCLUSIVO SRAG 2024"
    anots["holdout_externo"][0] = _fazer_anotacao("h_segredo", "fh_s", segredo_holdout, decisao="executar")
    # Inject identical question into treino so cosine == 1.0 against holdout[0]
    anots["treino"][0] = _fazer_anotacao("tr_vaza", "ftr_v", segredo_holdout, decisao="executar")
    reserva = [_fazer_anotacao("res_0", "fres_0", "Reserva limpa inédita", decisao="executar")]

    slot_map: dict[str, int] = {}

    def _embed_stub(textos: list[str]) -> np.ndarray:
        vecs = np.zeros((len(textos), 64), dtype=float)
        for idx, t in enumerate(textos):
            if "SECRETO HOLDOUT" in t:
                vecs[idx, 0] = 1.0
            else:
                if t not in slot_map:
                    slot_map[t] = len(slot_map) + 1
                vecs[idx, slot_map[t]] = 1.0
        return vecs

    res_desc = descontaminar_particoes_v7(
        anots,
        reserva_por_papel={"treino": reserva},
        limiar_cosseno=0.90,
        teto_esqueleto_k=20,
        max_passagens=2,
        embed_fn=_embed_stub,
    )
    assert res_desc["aprovado"] is True
    assert res_desc["historico_passagens"][0]["vazamentos_holdout_externo_cego"] == 1
    assert "res_0" in [a.id for a in res_desc["anotacoes_por_papel"]["treino"]]
    # Ensure holdout_externo IDs or texts are NOT exposed in audit payload
    serializado = json.dumps(
        {k: v for k, v in res_desc.items() if k != "anotacoes_por_papel"},
        ensure_ascii=False,
    )
    assert "h_segredo" not in serializado
    assert "tr_vaza" not in serializado

    # Exhausting max_passagens=2 with empty reserve leaves deficit -> aprovado is False
    res_fail = descontaminar_particoes_v7(anots, reserva_por_papel={"treino": []}, limiar_cosseno=0.90, max_passagens=2, embed_fn=_embed_stub)
    assert res_fail["aprovado"] is False
    assert res_fail["passagens_executadas"] <= 2

    # Rolling forbidden openings & diversity metrics
    textos_rep = ["Qual o total de casos em 2024?"] * 5 + [
        "Defina caso suspeito de sarampo.",
        "srag uti sp 24 me vê?",
        "Onde consulto protocolo de bloqueio vacinal em Campinas hoje?",
    ]
    aberturas = extrair_aberturas_proibidas(textos_rep, teto_proporcao=0.10, min_ocorrencias=2)
    assert "qual o" in aberturas
    assert "qual o total" not in aberturas

    def _embed_div(lista: list[str]) -> np.ndarray:
        return np.eye(len(lista), dtype=float)

    div = calcular_metricas_diversidade_v7(textos_rep, embed_fn=_embed_div)
    assert div["n"] == len(textos_rep)
    assert div["distinct_2"] > 0.0
    assert div["top5_trigramas_iniciais_pct"] > 0.2
    assert div["comprimento_palavras"]["p10"] <= div["comprimento_palavras"]["p50"] <= div["comprimento_palavras"]["p90"]
    assert div["nn_cosseno_medio"] == 0.0


@pytest.fixture
def amostra_probe_origem() -> list[AnotacaoNLU]:
    return [
        _fazer_anotacao(f"a_{i}", f"f_{i}", "Qual o total?", decisao=dec)
        for i, dec in enumerate(DECISOES_K5 * 5)
    ]


@pytest.mark.parametrize("proveniencias", [None, {}, {"outro_id": {"origem_dado": "v7_sintese"}}])
def test_shortcut_probe_exige_proveniencia_por_anotacao(amostra_probe_origem, proveniencias) -> None:
    with pytest.raises(ValueError, match=r"proveniência.*a_0"):
        executar_shortcut_probe(amostra_probe_origem, proveniencias=proveniencias, incluir_origem=True)


@pytest.mark.parametrize("campo", ["origem_dado", "origem"])
@pytest.mark.parametrize("valor", ["", "  ", None, "desconhecida"])
def test_shortcut_probe_rejeita_origem_invalida(amostra_probe_origem, campo, valor) -> None:
    linha = {campo: valor}
    if campo == "origem_dado":
        linha["origem"] = "v7_sintese"
    proveniencias = {a.id: linha for a in amostra_probe_origem}
    with pytest.raises(ValueError, match=r"origem.*a_0"):
        executar_shortcut_probe(amostra_probe_origem, proveniencias=proveniencias, incluir_origem=True)


@pytest.mark.parametrize("chave", ["anotacao_id", "blueprint_id"])
def test_shortcut_probe_rejeita_arquivo_provenance_sem_join_valido(amostra_probe_origem, tmp_path, chave) -> None:
    arquivo = tmp_path / "provenance.jsonl"
    linhas = [
        {"anotacao_id": a.id, "blueprint_id": f"bp_{a.id}"}
        for a in amostra_probe_origem
    ]
    if chave == "blueprint_id":
        for linha in linhas:
            linha["origem_dado"] = "v7_sintese"
    arquivo.write_text("\n".join(map(json.dumps, linhas)), encoding="utf-8")
    registros = map(json.loads, arquivo.read_text(encoding="utf-8").splitlines())
    proveniencias = {linha[chave]: linha for linha in registros}
    with pytest.raises(ValueError, match=r"(proveniência|origem).*a_0"):
        executar_shortcut_probe(amostra_probe_origem, proveniencias=proveniencias, incluir_origem=True)


def test_shortcut_probe_rejeita_proveniencia_parcial(amostra_probe_origem) -> None:
    proveniencias = {a.id: {"origem_dado": "v7_sintese"} for a in amostra_probe_origem[:-1]}
    with pytest.raises(ValueError, match=r"proveniência.*a_24"):
        executar_shortcut_probe(amostra_probe_origem, proveniencias=proveniencias, incluir_origem=True)


def test_shortcut_probe_preserva_zero_real_e_precedencia_da_origem(amostra_probe_origem) -> None:
    proveniencias = {
        a.id: {
            "origem_dado": "v7_sintese",
            "origem": "v6_legado" if a.componentes[0].decisao == "executar" else "v7_sintese",
        }
        for a in amostra_probe_origem
    }
    res = executar_shortcut_probe(amostra_probe_origem, proveniencias=proveniencias, incluir_origem=True)
    assert res["cramers_v_origem"] == 0.0
    assert res["aprovado"] is True

    for prov in proveniencias.values():
        del prov["origem_dado"]
    res_alias = executar_shortcut_probe(amostra_probe_origem, proveniencias=proveniencias, incluir_origem=True)
    assert res_alias["cramers_v_origem"] > 0.15
    assert res_alias["aprovado"] is False


def test_shortcut_probe_sem_origem_ignora_proveniencia_invalida(amostra_probe_origem) -> None:
    res = executar_shortcut_probe(amostra_probe_origem, proveniencias={}, incluir_origem=False)
    assert res["cramers_v_origem"] == 0.0
    assert res["aprovado"] is True


def test_shortcut_probe_avalia_ultimo_comp_apenas_multi_componente() -> None:
    decs = list(DECISOES_K5)
    limpos: list[AnotacaoNLU] = []
    vies_multi: list[AnotacaoNLU] = []
    # 60 itens: 10 de aridade 1 + 50 de aridade 2 (c_last 100% ortogonal a c0 vs c_last vazado em multi)
    for idx in range(60):
        dec_idx = decs[idx % 5]
        if idx < 10:
            txt_c0 = f"unario_tautologico_{dec_idx} item {idx}"
            anot = _fazer_anotacao(f"sp_ok_{idx}", f"f_ok_{idx}", txt_c0, decisao=dec_idx, num_comps=1)
            limpos.append(anot)
            vies_multi.append(anot)
        else:
            dec_last_ok = decs[(idx // 5) % 5]
            seg0 = f"inicio epidemiologia {idx}"
            seg1_ok = f"desfecho independente grupo_{dec_last_ok} bloco"
            seg1_bias = f"fechamento exclusivo marcador_{dec_idx}_vazado bloco"
            comps_ok = [
                ComponenteNLU(id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=len(seg0), texto=seg0), decisao=dec_idx, depende_de=[]),
                ComponenteNLU(id="c1", trecho=Trecho(fonte="pergunta", inicio=len(seg0) + 3, fim=len(seg0) + 3 + len(seg1_ok), texto=seg1_ok), decisao=dec_last_ok, depende_de=["c0"]),
            ]
            comps_bias = [
                ComponenteNLU(id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=len(seg0), texto=seg0), decisao=dec_idx, depende_de=[]),
                ComponenteNLU(id="c1", trecho=Trecho(fonte="pergunta", inicio=len(seg0) + 3, fim=len(seg0) + 3 + len(seg1_bias), texto=seg1_bias), decisao=dec_idx, depende_de=["c0"]),
            ]
            limpos.append(AnotacaoNLU(versao="2.0.0", id=f"sp_ok_{idx}", familia_id=f"f_ok_{idx}", entrada=EntradaNLU(pergunta=f"{seg0} e {seg1_ok}", historico=[]), componentes=comps_ok, esclarecimento=None))
            vies_multi.append(AnotacaoNLU(versao="2.0.0", id=f"sp_b_{idx}", familia_id=f"f_b_{idx}", entrada=EntradaNLU(pergunta=f"{seg0} e {seg1_bias}", historico=[]), componentes=comps_bias, esclarecimento=None))

    res_limpo = executar_shortcut_probe(limpos, decisao_chance=0.2, margem=0.12)
    assert res_limpo["n_itens"] == 60
    assert res_limpo["n_itens_multi_ultimo_comp"] == 50
    assert res_limpo["acuracia_hipotese_ultimo_comp"] <= 0.30

    res_bias = executar_shortcut_probe(vies_multi, decisao_chance=0.2, margem=0.08)
    assert res_bias["n_itens_multi_ultimo_comp"] == 50
    assert res_bias["aprovado"] is False
    assert res_bias["acuracia_hipotese_ultimo_comp"] >= 0.80


def test_extrair_aberturas_proibidas_ordena_por_frequencia_e_deduplica_trigramas() -> None:
    textos: list[str] = []
    # 21 bigramas começando por "a.." com 3 ocorrências cada (63 itens)
    for i in range(21):
        textos.extend([f"a{i:02d} beta gama caso {j}" for j in range(3)])
    # Bigrama dominante começando por "q.." (10 ocorrências, todas com o mesmo trigrama)
    textos.extend([f"Qual foi a incidência de dengue {j}?" for j in range(10)])
    # Abaixo de min_ocorrencias=2
    textos.append("Zika hoje em recorte único.")

    proibidas = extrair_aberturas_proibidas(textos, teto_proporcao=0.02, min_ocorrencias=2)

    # Tique mais frequente vem primeiro (sobrevive ao corte [:20] do prompt)
    assert proibidas[0] == "qual foi"
    # Trigrama coberto pelo bigrama não desperdiça vaga
    assert "qual foi a" not in proibidas
    assert "a00 beta gama" not in proibidas
    # Desempate determinístico alfabético para contagens iguais
    assert proibidas[1:4] == ["a00 beta", "a01 beta", "a02 beta"]
    assert len(proibidas) == 22
    # Abertura abaixo de min_ocorrencias não entra
    assert "zika hoje" not in proibidas


def test_extrair_aberturas_proibidas_respeita_fronteira_teto_proporcao() -> None:
    # 2/100 == 0.02 (não supera teto_proporcao=0.02); 3/100 == 0.03 (supera)
    textos = (
        ["Qual a taxa de dengue?"] * 3
        + ["Mostre os óbitos de zika."] * 2
        + [f"item{i} unico texto" for i in range(95)]
    )

    proibidas = extrair_aberturas_proibidas(textos, teto_proporcao=0.02, min_ocorrencias=2)

    assert proibidas == ["qual a"]
