"""Testes unitários de blueprints enxutos, realização inline e filtragem em 2 níveis (ADR-007)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dataset_analitico.corpus.alinhador_spans import (
    MotivoRejeicaoAlinhador,
    SpecComponenteBlueprint,
    alinhar_marcadores_inline,
)
from dataset_analitico.corpus.filtro_qualidade import (
    avaliar_round_trip_nivel2,
    filtrar_nivel1_deterministico_e_local,
    montar_prompt_round_trip,
)
from dataset_analitico.corpus.planejador_blueprints import (
    construir_arestas_padrao_dag,
    gerar_blueprints_auxiliares,
    gerar_blueprints_de_plano,
)
from dataset_analitico.corpus.realizador import (
    DEFAULT_MODEL_ID,
    acumular_telemetria_estilo,
    calcular_prompt_hash_instrucoes,
    carregar_cache_realizacoes_jsonl,
    montar_prompt_lote_realizacao,
    preparar_lotes_realizacao,
    processar_respostas_lote,
    salvar_cache_realizacoes_jsonl,
)
from dataset_analitico.corpus.recursos import (
    ESTILOS_SUPERFICIE,
    MODOS_RELACAO_DISCURSO,
    detectar_vazamento_local_texto,
    particionar_paragrafos_manuais_por_papel,
)
from dataset_analitico.corpus.desenho import (
    carregar_e_validar_desenho,
    derivar_tabela_viabilidade_3d,
    resolver_plano_testemunha_papel,
)
from epidemai.nlu.contrato_nlu_unificado import ComponenteNLU, Trecho
from epidemai.nlu.grafos_nlu import classificar_topologia_componentes


def test_particionamento_disjunto_manuais_e_planejador() -> None:
    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    por_papel = particionar_paragrafos_manuais_por_papel()
    vistos: set[int] = set()
    for papel, lista in por_papel.items():
        ids = {a.idx_paragrafo for a in lista}
        assert len(ids) == len(lista)
        assert not (vistos & ids), f"sobreposição de manual em {papel}"
        vistos.update(ids)
        assert len(lista) >= 20

    plano_dev = resolver_plano_testemunha_papel("dev_interno", desenho.particoes_planejadas["dev_interno"], desenho)
    bps = gerar_blueprints_de_plano(papel="dev_interno", plano_papel=plano_dev, ancoras_manuais=por_papel["dev_interno"])
    assert len(bps) == 150
    estilos = {b.estilo for b in bps}
    assert estilos == set(ESTILOS_SUPERFICIE)
    pares = [b.par_minimo_id for b in bps if b.par_minimo_id is not None]
    assert len(pares) >= 4
    celulas_fatorial = {
        (bool(any(c.depende_de for c in b.componentes)), b.modo_relacao)
        for b in bps
        if b.aridade >= 2
    }
    assert celulas_fatorial == {
        (dep, modo) for dep in (False, True) for modo in MODOS_RELACAO_DISCURSO
    }


def _texto_sintetico_comp(c: Any, bid: str) -> str:
    ag = c.slots.get("agravo")
    if c.decisao == "executar" and ag:
        return f"dados de {ag} no recorte {c.id} de {bid}"
    return f"consulta {c.id} de {bid}"


def test_realizador_inline_e_filtros_2_niveis() -> None:
    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    por_papel = particionar_paragrafos_manuais_por_papel()
    plano_dev = resolver_plano_testemunha_papel("dev_interno", desenho.particoes_planejadas["dev_interno"], desenho)
    bps = gerar_blueprints_de_plano(papel="dev_interno", plano_papel=plano_dev, ancoras_manuais=por_papel["dev_interno"])[:4]

    lotes = preparar_lotes_realizacao(bps, tamanho_lote=2)
    assert len(lotes) == 2
    prompt = montar_prompt_lote_realizacao(lotes[0], aberturas_proibidas=["qual o total"])
    assert "qual o total" in prompt

    respostas = []
    for bp in bps:
        partes = [f"[[{c.id}|{_texto_sintetico_comp(c, bp.blueprint_id)}]]" for c in bp.componentes]
        evs = [
            int(c.slots["ancora_manual"]["idx_paragrafo"])
            for c in bp.componentes
            if c.decisao == "documental" and "ancora_manual" in c.slots
        ]
        respostas.append(
            {
                "blueprint_id": bp.blueprint_id,
                "historico": ["Contexto anterior sobre vigilância em São Luís."] if bp.tem_historico else [],
                "pergunta_marcada": (" e ".join(partes)) + "?",
                "evidencias_citadas": evs,
            },
        )

    mapa = {bp.blueprint_id: bp for bp in bps}
    res_proc = processar_respostas_lote(respostas, mapa_blueprints=mapa)
    assert len(res_proc["aprovados"]) == 4

    # Replace any documental component in a copy so Nivel 1 without local CE tests non-doc cleanly
    regs_exec = [r for r in res_proc["aprovados"] if all(c["decisao"] != "documental" for c in r["anotacao"]["componentes"])]
    aprov_n1, quar_n1 = filtrar_nivel1_deterministico_e_local(regs_exec)
    assert len(aprov_n1) == len(regs_exec)
    assert quar_n1 == []

    prompt_rt = montar_prompt_round_trip(aprov_n1)
    assert "ITENS:" in prompt_rt
    if aprov_n1:
        aid0 = aprov_n1[0]["anotacao"]["id"]
        julg = {
            aid0: {
                "id": aid0,
                "componentes": [{"id": c["id"], "decisao": "fora_escopo", "depende_de": []} for c in aprov_n1[0]["anotacao"]["componentes"]],
            },
        }
        aprov_n2, quar_n2, res_rt = avaliar_round_trip_nivel2(aprov_n1, julg)
        if aprov_n1[0]["anotacao"]["componentes"][0]["decisao"] != "fora_escopo":
            assert len(quar_n2) == 1
            assert res_rt["rejeitados_round_trip"] == 1


def test_construir_corpus_adr007_v7_com_stub_embed(tmp_path: Path) -> None:
    import numpy as np
    from dataset_analitico.corpus.construtor import construir_corpus_adr007_v7
    from dataset_analitico.corpus.particoes import PAPEIS_V7
    from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho

    decs = ["executar", "clarificar", "fora_escopo", "nao_respondível", "documental"]
    anots: dict[str, list[AnotacaoNLU]] = {p: [] for p in PAPEIS_V7}
    provs: dict[str, dict] = {}
    for p in PAPEIS_V7:
        for i in range(10):
            dec = decs[i % 5]
            txt = f"Clausula {p} {i} sobre {dec}"
            pre = "Por favor, " if (i // 5 == 0) else ""
            perg = f"{pre}{txt}?"
            aid = f"adr_{p}_{i}"
            fid = f"fam_adr_{p}_{i}"
            anots[p].append(
                AnotacaoNLU(
                    versao="2.0.0",
                    id=aid,
                    familia_id=fid,
                    entrada=EntradaNLU(pergunta=perg, historico=["Turno previo"] if (i // 5 == 1) else []),
                    componentes=[
                        ComponenteNLU(
                            id="c0",
                            trecho=Trecho(fonte="pergunta", inicio=len(pre), fim=len(pre) + len(txt), texto=txt),
                            decisao=dec,
                            depende_de=[],
                        ),
                    ],
                    esclarecimento=None,
                ),
            )
            provs[aid] = {
                "id": aid,
                "familia_id": fid,
                "origem": "sintetico_v7",
                "raiz_id": f"rz_{p}_{i}",
                "template_id": f"tpl_{p}_{i}",
                "origem_dado": "v7_sintese_manual",
                "metodo_validacao": "nli_cruzado_local",
                "revisao_humana": False,
                "evidencia_revisao": {"autor": "gerador", "revisor": "juiz_local"},
            }

    desenho_min = tmp_path / "desenho_min.json"
    desenho_min.write_text(
        Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json").read_text(encoding="utf-8")
        .replace('"perguntas": 4000', '"perguntas": 10')
        .replace('"representaveis": 4000', '"representaveis": 10')
        .replace('"indice_por_decisao": 800', '"indice_por_decisao": 2')
        .replace('"por_componentes_representaveis": {"1": 800, "2": 1200, "3": 1200, "4": 800}', '"por_componentes_representaveis": {"1": 10}')
        .replace('"min_convergentes": 250', '"min_convergentes": 0')
        .replace('"min_divergentes": 250', '"min_divergentes": 0')
        .replace('"perguntas": 150', '"perguntas": 10')
        .replace('"representaveis": 150', '"representaveis": 10')
        .replace('"indice_por_decisao": 30', '"indice_por_decisao": 2')
        .replace('"por_componentes_representaveis": {"1": 30, "2": 45, "3": 45, "4": 30}', '"por_componentes_representaveis": {"1": 10}')
        .replace('"min_convergentes": 15', '"min_convergentes": 0')
        .replace('"min_divergentes": 15', '"min_divergentes": 0')
        .replace('"por_decisao": 30, "por_aridade": 30, "por_topologia_principal": 30', '"por_decisao": 1, "por_aridade": 1')
        .replace('"por_decisao": 24, "por_aridade": 20', '"por_decisao": 1, "por_aridade": 1'),
        encoding="utf-8",
    )

    slots: dict[str, int] = {}

    def _emb(textos: list[str]) -> np.ndarray:
        mat = np.zeros((len(textos), 64), dtype=float)
        for j, t in enumerate(textos):
            if t not in slots:
                slots[t] = len(slots)
            mat[j, slots[t] % 64] = 1.0
        return mat

    res = construir_corpus_adr007_v7(
        tmp_path / "out_v7",
        anotacoes_por_papel=anots,
        proveniencias_por_id=provs,
        desenho_path=desenho_min,
        validar_tokenizador=False,
        embed_fn=_emb,
    )
    assert res["cobertura"]["atende_criterios"] is True
    assert (tmp_path / "out_v7" / "auditoria_vazamento_v7.json").is_file()
    assert (tmp_path / "out_v7" / "proveniencia_v7.jsonl").is_file()
    assert (tmp_path / "out_v7" / "manifesto_holdout_externo_v7.json").is_file()


def test_ordem_reversa_preserva_indice_e_pares_minimos_reais() -> None:
    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    por_papel = particionar_paragrafos_manuais_por_papel()
    plano_treino = resolver_plano_testemunha_papel("treino", desenho.particoes_planejadas["treino"], desenho)
    bps = gerar_blueprints_de_plano(
        papel="treino",
        plano_papel=plano_treino,
        ancoras_manuais=por_papel["treino"],
        taxa_arestas_reversas=0.35,
        seed=777,
    )

    # Invariante 4: todas as 13 celulas (a, t) batem com classificar_topologia_componentes
    for ar, topos in derivar_tabela_viabilidade_3d().items():
        for top in topos:
            deps = construir_arestas_padrao_dag(ar, top)
            comps = [
                ComponenteNLU(id=f"c{i}", trecho=Trecho(fonte="pergunta", inicio=i, fim=i + 1, texto="x"), decisao="executar", depende_de=deps[i])
                for i in range(ar)
            ]
            assert classificar_topologia_componentes(comps) == top

    reversos = [b for b in bps if b.eh_ordem_reversa]
    assert reversos
    assert any(b.topologia == "convergente" for b in reversos)
    celulas = {
        (bool(any(c.depende_de for c in bp.componentes)), bp.modo_relacao)
        for bp in bps
        if bp.aridade >= 2
    }
    assert celulas == {(dep, m) for dep in (False, True) for m in MODOS_RELACAO_DISCURSO}
    for bp in bps:
        if bp.aridade == 1:
            assert bp.modo_relacao is None
        else:
            assert bp.modo_relacao in MODOS_RELACAO_DISCURSO
            assert not hasattr(bp, "conectivo_sugerido")
    for bp in reversos:
        assert bp.cenario_canonico_id.startswith(f"{bp.topologia}|")
        por_id = {c.id: c for c in bp.componentes}
        idx_zero = [c for c in bp.componentes if c.ordem_discurso == 0]
        assert len(idx_zero) == 1
        assert idx_zero[0].decisao == bp.decisao_indice
        tem_reversa_real = any(
            c.ordem_discurso < por_id[pai].ordem_discurso
            for c in bp.componentes
            for pai in c.depende_de
        )
        assert tem_reversa_real, f"falsa aresta reversa em {bp.blueprint_id} ({bp.topologia})"

    # Invariante 3: pares minimos estritamente adjacentes, no mesmo lote e identicos em superficie/estrutura
    lotes = preparar_lotes_realizacao(bps[:40], tamanho_lote=15)
    mapa_lote_par: dict[str, int] = {}
    for l_idx, lote in enumerate(lotes):
        for b in lote:
            if b.par_minimo_id is not None:
                mapa_lote_par.setdefault(b.par_minimo_id, l_idx)
                assert mapa_lote_par[b.par_minimo_id] == l_idx
    por_par: dict[str, list] = {}
    for pos, bp in enumerate(bps):
        if bp.par_minimo_id is not None:
            por_par.setdefault(bp.par_minimo_id, []).append((pos, bp))
    assert por_par
    fronteiras = set()
    for pid, grupo in por_par.items():
        assert len(grupo) == 2, pid
        (p_a, a), (p_b, b) = grupo
        assert p_b == p_a + 1, f"par {pid} não está adjacente"
        assert (a.aridade, a.topologia, a.estilo, a.canal, a.densidade_slots, a.tem_preambulo, a.eh_ordem_reversa, a.modo_relacao) == (
            b.aridade, b.topologia, b.estilo, b.canal, b.densidade_slots, b.tem_preambulo, b.eh_ordem_reversa, b.modo_relacao
        )
        fronteiras.add(tuple(sorted((a.decisao_indice, b.decisao_indice))))
    assert ("documental", "executar") in fronteiras
    assert ("clarificar", "executar") in fronteiras
    assert ("fora_escopo", "nao_respondível") in fronteiras

    # Invariante 1: zero colisao entre principais e auxiliares
    aux_esc = gerar_blueprints_auxiliares(
        papel="treino", quantidade=0, ancoras_manuais=por_papel["treino"], plano_papel=plano_treino, fator_escala=0.05,
    )
    assert {(b.aridade, b.topologia) for b in aux_esc} >= {(3, "convergente"), (4, "linear")}
    uniao = bps + aux_esc
    assert len({b.blueprint_id for b in uniao}) == len(uniao)
    assert len({b.raiz_id for b in uniao}) == len(uniao)
    aux_todos = gerar_blueprints_auxiliares(
        papel="dev_cal_limiares", quantidade=70, ancoras_manuais=por_papel["dev_cal_limiares"],
    )
    assert len({(b.aridade, b.topologia) for b in aux_todos}) == 13


def test_blindagem_lotes_pos_llm_pares_e_cache_atomico(tmp_path: Path) -> None:
    import pytest

    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    por_papel = particionar_paragrafos_manuais_por_papel()
    plano_dev = resolver_plano_testemunha_papel("dev_interno", desenho.particoes_planejadas["dev_interno"], desenho)
    plano_ho = resolver_plano_testemunha_papel("holdout_externo", desenho.particoes_planejadas["holdout_externo"], desenho)
    bps_dev = gerar_blueprints_de_plano(papel="dev_interno", plano_papel=plano_dev, ancoras_manuais=por_papel["dev_interno"])
    bps_ho = gerar_blueprints_de_plano(papel="holdout_externo", plano_papel=plano_ho, ancoras_manuais=por_papel["holdout_externo"])

    with pytest.raises(ValueError, match="papéis distintos"):
        preparar_lotes_realizacao([bps_dev[0], bps_ho[0]], tamanho_lote=10)

    # Seleciona os 4 primeiros (2 pares minimos inteiros) + 1 com historico
    bp_hist = next(b for b in bps_dev[4:] if b.tem_historico)
    amostra = bps_dev[:4] + [bp_hist]
    mapa = {b.blueprint_id: b for b in amostra}

    # Monta respostas com violacoes intencionais + 1 membro valido de par cujo parceiro falha
    resps = []
    for idx, b in enumerate(amostra):
        partes = [f"[[{c.id}|{_texto_sintetico_comp(c, b.blueprint_id)} no Maranhão]]" for c in b.componentes]
        evs = [
            int(c.slots["ancora_manual"]["idx_paragrafo"])
            for c in b.componentes
            if c.decisao == "documental" and "ancora_manual" in c.slots
        ]
        if idx == 0:
            # Parceiro A vaza UF/localidade de outro papel (São Paulo = treino)
            resp = {"blueprint_id": b.blueprint_id, "historico": [], "pergunta_marcada": "[[c0|dados de dengue em São Paulo para teste]]?", "evidencias_citadas": evs}
        elif b.blueprint_id == bp_hist.blueprint_id:
            # Tipo errado em historico (string em vez de list[str])
            resp = {"blueprint_id": b.blueprint_id, "historico": "string invalida", "pergunta_marcada": " e ".join(partes) + "?", "evidencias_citadas": evs}
        else:
            resp = {
                "blueprint_id": b.blueprint_id,
                "historico": ["Contexto em São Luís."] if b.tem_historico else [],
                "pergunta_marcada": (" e ".join(partes)) + "?",
                "evidencias_citadas": evs,
            }
        resps.append(resp)

    res = processar_respostas_lote(resps, mapa_blueprints=mapa)
    aprov_ids = {r["blueprint_id"] for r in res["aprovados"]}
    # Par 0 (idx 0 e idx 1) descartado atomicamente porque idx 0 vazou São Paulo
    assert amostra[0].blueprint_id not in aprov_ids
    assert amostra[1].blueprint_id not in aprov_ids
    assert bp_hist.blueprint_id not in aprov_ids
    assert "VAZAMENTO_LEXICAL_PAPEL" in str(res["telemetria_estilo"]["motivos_por_estilo"])
    assert "HISTORICO_TIPO_INVALIDO" in str(res["telemetria_estilo"]["motivos_por_estilo"])
    assert "PAR_MINIMO_INCOMPLETO" in str(res["telemetria_estilo"]["motivos_por_estilo"])

    # Testa evidencias_citadas com bool ou fora do blueprint em item documental
    bp_doc = next(b for b in bps_dev if any(c.decisao == "documental" for c in b.componentes))
    r_bad_ev = processar_respostas_lote(
        [
            {
                "blueprint_id": bp_doc.blueprint_id,
                "historico": ["Ctx"] if bp_doc.tem_historico else [],
                "pergunta_marcada": (" e ".join(f"[[{c.id}|consulta protocolo {c.id}]]" for c in bp_doc.componentes)) + "?",
                "evidencias_citadas": [True],
            },
        ],
        mapa_blueprints={bp_doc.blueprint_id: bp_doc},
    )
    assert r_bad_ev["aprovados"] == []
    assert "EVIDENCIAS_TIPO_INVALIDO" in r_bad_ev["telemetria_estilo"]["motivos_por_estilo"][bp_doc.estilo]

    # Cache atomico com spec_hash
    cache_p = tmp_path / "cache.jsonl"
    if res["aprovados"]:
        salvar_cache_realizacoes_jsonl(cache_p, res["aprovados"])
        carregado = carregar_cache_realizacoes_jsonl(cache_p, mapa_blueprints=mapa)
        assert set(carregado) == aprov_ids
        # Altera especificacao de um aprovado -> spec_hash invalida entrada obsoleta
        bid_ok = next(iter(aprov_ids))
        mapa[bid_ok].componentes[0].slots["agravo"] = "malária_mutada"
        assert bid_ok not in carregar_cache_realizacoes_jsonl(cache_p, mapa_blueprints=mapa)

    acum = acumular_telemetria_estilo([res["telemetria_estilo"], r_bad_ev["telemetria_estilo"]], n_min_alerta=100)
    assert acum["alerta_vies_sobrevivencia"] is False


def test_correcoes_dag_heranca_reversa_uniformidade_e_round_trip() -> None:
    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    por_papel = particionar_paragrafos_manuais_por_papel()
    plano_treino = resolver_plano_testemunha_papel("treino", desenho.particoes_planejadas["treino"], desenho)
    bps = gerar_blueprints_de_plano(
        papel="treino",
        plano_papel=plano_treino,
        ancoras_manuais=por_papel["treino"],
        taxa_arestas_reversas=0.25,
        seed=20261122,
    )

    multi = [bp for bp in bps if bp.aridade >= 2]
    assert multi
    iguais_idx_ult = 0
    verificou_reversa_heranca = False
    for bp in bps:
        nos_pais = {dep for c in bp.componentes for dep in c.depende_de}
        por_id = {c.id: c for c in bp.componentes}
        ordenados = sorted(bp.componentes, key=lambda c: c.ordem_discurso)
        if bp.aridade >= 2 and ordenados[-1].decisao == ordenados[0].decisao:
            iguais_idx_ult += 1

        for c in bp.componentes:
            conectado = bool(c.depende_de) or (c.id in nos_pais)
            if conectado and c.decisao == "fora_escopo":
                assert c.slots.get("motivo_fora_escopo") != "assunto_fora_saude_publica"
            if (c.id in nos_pais) and c.decisao == "fora_escopo":
                assert c.slots.get("motivo_fora_escopo") != "prescricao_clinica_individual"
            if len(c.depende_de) >= 2 and c.ordem_discurso != 0:
                assert c.decisao != "documental"
            if conectado and c.decisao == "documental":
                assert "agravo" in c.slots
            if c.depende_de and c.decisao == "clarificar":
                slots_pais = {
                    k
                    for dep in c.depende_de
                    for k in ("agravo", "local", "periodo")
                    if por_id[dep].slots.get(k) is not None
                }
                if len(slots_pais) < 3 or bp.densidade_slots != "minima":
                    assert c.slots.get("slot_ausente_ou_ambiguo") not in slots_pais

        if bp.eh_ordem_reversa:
            ord0 = ordenados[0]
            assert ord0.depende_de
            pai = por_id[ord0.depende_de[0]]
            if "agravo" in pai.slots and "agravo" in ord0.slots:
                assert ord0.slots["agravo"] == pai.slots["agravo"]
                verificou_reversa_heranca = True
            if "periodo" in pai.slots and "periodo" in ord0.slots:
                assert ord0.slots["periodo"] == pai.slots["periodo"]

    assert verificou_reversa_heranca
    assert (iguais_idx_ult / len(multi)) < 0.32

    prompt_rt = montar_prompt_round_trip(
        [
            {
                "anotacao": {
                    "id": "v7_rt_check",
                    "entrada": {"historico": [], "pergunta": "Teste"},
                    "componentes": [{"id": "c0", "trecho": {"texto": "Teste"}}],
                },
            },
        ],
    )
    assert "nexo causal" in prompt_rt.lower()
    assert "catafórica" in prompt_rt.lower()
    assert "depende_de" in prompt_rt


def test_prompt_realizacao_explicita_fronteiras_saneadas_v6() -> None:
    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    por_papel = particionar_paragrafos_manuais_por_papel()
    plano_dev = resolver_plano_testemunha_papel("dev_interno", desenho.particoes_planejadas["dev_interno"], desenho)
    bps = gerar_blueprints_de_plano(papel="dev_interno", plano_papel=plano_dev, ancoras_manuais=por_papel["dev_interno"])[:2]

    prompt = montar_prompt_lote_realizacao(bps)
    assert "FRONTEIRAS SANEADAS" in prompt
    assert "FORA" in prompt
    assert "DENTRO" in prompt
    assert "a partir" in prompt

    specs = [
        SpecComponenteBlueprint(id="c0", decisao="executar", depende_de=()),
        SpecComponenteBlueprint(id="c1", decisao="executar", depende_de=("c0",)),
    ]
    res_ok = alinhar_marcadores_inline(
        item_id="v7_fronteira_fora",
        familia_id="fam_fronteira",
        pergunta_marcada="[[c0|taxa de dengue no Recife nas SE 27 a 39 de 2022]] e, a partir desse levantamento, [[c1|qual a distribuição por faixa etária desses casos]]?",
        especificacoes=specs,
    )
    assert res_ok.aprovado is True

    res_rej = alinhar_marcadores_inline(
        item_id="v7_fronteira_dentro",
        familia_id="fam_fronteira",
        pergunta_marcada="[[c0|taxa de dengue no Recife nas SE 27 a 39 de 2022]] e [[c1|a partir desse levantamento, qual a distribuição por faixa etária desses casos]]?",
        especificacoes=specs,
    )
    assert res_rej.aprovado is False
    assert res_rej.motivo_rejeicao == MotivoRejeicaoAlinhador.FRONTEIRA_NAO_SANEADA


def test_vazamento_local_ibge_estrutural_zero_falsos_positivos() -> None:
    leaks = [
        ("dev_interno", "dados em São Paulo para teste"),
        ("dev_interno", "dengue em sao paulo"),
        ("holdout_externo", "campinas"),
        ("holdout_externo", "em campinas"),
        ("treino", "casos em Mossoró"),
        ("treino", "casos em mossoro"),
        ("holdout_externo", "surto em Campinas"),
        ("treino", "no bairro Nova Betânia"),
        ("treino", "no bairro nova betania"),
        ("treino", "dengue em Nova Betânia"),
        ("holdout_externo", "casos em Savassi"),
        ("holdout_externo", "casos em Saúde/BA"),
        ("treino", "dengue em Campo Grande/MS"),
        ("dev_interno", "casos no Pará"),
        ("treino", "bairro Centro, em Mossoró"),
    ]
    for papel, texto in leaks:
        assert detectar_vazamento_local_texto(texto, papel) is not None, (papel, texto)

    assert detectar_vazamento_local_texto("casos em Paraná/RN", "holdout_externo") is None
    assert detectar_vazamento_local_texto("casos no Rio Grande do Norte", "holdout_externo") is None

    frases_medicas = [
        "serviços de saúde e Ministério da Saúde para análise",
        "doença de Chagas e teste ELISA com agentes STORCH",
        "fosfato de oseltamivir em melhora franca e modelo estatístico",
        "marco regulatório da reserva técnica e passos do protocolo",
        "vitória da equipe na casa de taipa ou sapê no Sertão Pernambucano",
        "dados para investigação em adultos",
    ]
    for frase in frases_medicas:
        assert detectar_vazamento_local_texto(frase, "dev_cal_limiares") is None, frase

    lim_path = Path("data/dataset_analitico/nlu_unificado/v7/dev_cal_limiares.jsonl")
    for linha in lim_path.read_text(encoding="utf-8").splitlines():
        if not linha.strip():
            continue
        reg = json.loads(linha)
        for texto in [reg["entrada"]["pergunta"], *reg["entrada"]["historico"]]:
            assert detectar_vazamento_local_texto(texto, "dev_cal_limiares") is None, reg["id"]

    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    por_papel = particionar_paragrafos_manuais_por_papel()
    plano_dev = resolver_plano_testemunha_papel("dev_interno", desenho.particoes_planejadas["dev_interno"], desenho)
    bps = gerar_blueprints_de_plano(papel="dev_interno", plano_papel=plano_dev, ancoras_manuais=por_papel["dev_interno"])[:2]
    prompt_real = montar_prompt_lote_realizacao(bps)
    assert "granularidade_local" in prompt_real
    assert "bairro Nova Betânia" in prompt_real
    assert "conectivo_sugerido" not in prompt_real

    prompt_rt = montar_prompt_round_trip(
        [{"anotacao": {"id": "rt_b", "entrada": {"historico": [], "pergunta": "Teste"}, "componentes": [{"id": "c0", "trecho": {"texto": "Teste"}}]}}],
    )
    assert "Mossoró" in prompt_rt
    assert "Nova Betânia" in prompt_rt


def test_validacoes_pos_llm_temporal_implicita_slots_e_round_trip_ascii() -> None:
    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    por_papel = particionar_paragrafos_manuais_por_papel()
    plano_ho = resolver_plano_testemunha_papel("holdout_externo", desenho.particoes_planejadas["holdout_externo"], desenho)
    bps = gerar_blueprints_de_plano(papel="holdout_externo", plano_papel=plano_ho, ancoras_manuais=por_papel["holdout_externo"], seed=321)

    bp_exec = next(b for b in bps if b.aridade == 1 and b.decisao_indice == "executar" and not b.tem_historico)
    evs_exec = []
    r_temp = processar_respostas_lote(
        [{"blueprint_id": bp_exec.blueprint_id, "historico": [], "pergunta_marcada": f"[[c0|casos de {bp_exec.componentes[0].slots['agravo']} em SE 10 de 2022]]?", "evidencias_citadas": evs_exec}],
        mapa_blueprints={bp_exec.blueprint_id: bp_exec},
    )
    assert "VAZAMENTO_TEMPORAL_PAPEL" in str(r_temp["telemetria_estilo"]["motivos_por_estilo"])

    r_sem_ag = processar_respostas_lote(
        [{"blueprint_id": bp_exec.blueprint_id, "historico": [], "pergunta_marcada": "[[c0|total de notificações na rede em janeiro de 2026]]?", "evidencias_citadas": evs_exec}],
        mapa_blueprints={bp_exec.blueprint_id: bp_exec},
    )
    assert "SLOT_OBRIGATORIO_AUSENTE_TEXTO" in str(r_sem_ag["telemetria_estilo"]["motivos_por_estilo"])

    bp_imp = next(
        b for b in bps
        if b.aridade >= 2 and b.modo_relacao == "implicita" and not b.tem_historico and b.par_minimo_id is None
    )
    partes_ok = [f"[[{c.id}|{_texto_sintetico_comp(c, bp_imp.blueprint_id)}]]" for c in bp_imp.componentes]
    evs_imp = [int(c.slots["ancora_manual"]["idx_paragrafo"]) for c in bp_imp.componentes if c.decisao == "documental"]
    r_imp = processar_respostas_lote(
        [{"blueprint_id": bp_imp.blueprint_id, "historico": [], "pergunta_marcada": " e depois, com base nisso, " + " e ".join(partes_ok) + "?", "evidencias_citadas": evs_imp}],
        mapa_blueprints={bp_imp.blueprint_id: bp_imp},
    )
    assert "CONECTIVO_EXPLICITO_EM_IMPLICITA" in str(r_imp["telemetria_estilo"]["motivos_por_estilo"])

    plano_tr = resolver_plano_testemunha_papel("treino", desenho.particoes_planejadas["treino"], desenho)
    bps_tr = gerar_blueprints_de_plano(papel="treino", plano_papel=plano_tr, ancoras_manuais=por_papel["treino"], seed=7)
    bp_clar_per = next(
        (
            b for b in bps + bps_tr
            if b.aridade == 1
            and not b.tem_historico
            and b.componentes[0].decisao == "clarificar"
            and b.componentes[0].slots.get("tipo_ambiguidade") == "ausencia_slot"
            and b.componentes[0].slots.get("slot_ausente_ou_ambiguo") == "periodo"
        ),
        None,
    )
    assert bp_clar_per is not None
    ag_cl = bp_clar_per.componentes[0].slots["agravo"]
    ano_leak = 2022 if bp_clar_per.papel == "treino" else 2026
    r_cl = processar_respostas_lote(
        [{"blueprint_id": bp_clar_per.blueprint_id, "historico": [], "pergunta_marcada": f"[[c0|total de {ag_cl} em janeiro de {ano_leak}]]?", "evidencias_citadas": []}],
        mapa_blueprints={bp_clar_per.blueprint_id: bp_clar_per},
    )
    assert "SLOT_AUSENTE_PREENCHIDO_CLARIFICAR" in str(r_cl["telemetria_estilo"]["motivos_por_estilo"])

    # Normalizacao tolerante de nao_respondivel ASCII no juiz Round-Trip
    aprov_rt, quar_rt, res_rt = avaliar_round_trip_nivel2(
        [{"anotacao": {"id": "rt_ascii", "componentes": [{"id": "c0", "decisao": "nao_respondível", "depende_de": []}]}}],
        {"rt_ascii": {"id": "rt_ascii", "componentes": [{"id": "c0", "decisao": "nao_respondivel", "depende_de": []}]}},
    )
    assert len(aprov_rt) == 1 and not quar_rt and res_rt["concordancia_decisao"] == 1.0

    # Ajuste #4: dev_interno rejeita ano solto 2024 mesmo com data_referencia 2024-03-23
    plano_dev = resolver_plano_testemunha_papel("dev_interno", desenho.particoes_planejadas["dev_interno"], desenho)
    bps_dev = gerar_blueprints_de_plano(papel="dev_interno", plano_papel=plano_dev, ancoras_manuais=por_papel["dev_interno"], seed=123)
    bp_dev_exec = next(b for b in bps_dev if b.aridade == 1 and b.decisao_indice == "executar" and not b.tem_historico)
    r_dev_2024 = processar_respostas_lote(
        [{"blueprint_id": bp_dev_exec.blueprint_id, "historico": [], "pergunta_marcada": f"[[c0|total de {bp_dev_exec.componentes[0].slots['agravo']} em 2024]]?", "evidencias_citadas": []}],
        mapa_blueprints={bp_dev_exec.blueprint_id: bp_dev_exec},
    )
    assert "VAZAMENTO_TEMPORAL_PAPEL" in str(r_dev_2024["telemetria_estilo"]["motivos_por_estilo"])

    # Pares minimos preservam c1..ck de fundo identicos e mesma metrica no no contrastado quando ambos usam metrica
    pares_tr: dict[str, list[Any]] = {}
    for b in bps_tr:
        if b.par_minimo_id:
            pares_tr.setdefault(b.par_minimo_id, []).append(b)
    for grupo in pares_tr.values():
        a, b = grupo
        fundo_a = [c.slots for c in a.componentes if c.ordem_discurso != 0]
        fundo_b = [c.slots for c in b.componentes if c.ordem_discurso != 0]
        assert fundo_a == fundo_b
        ca = next(c for c in a.componentes if c.ordem_discurso == 0)
        cb = next(c for c in b.componentes if c.ordem_discurso == 0)
        if "metrica" in ca.slots and "metrica" in cb.slots:
            assert ca.slots["metrica"] == cb.slots["metrica"]

    # Sem duplicacao OOD desnecessaria intra-exemplo em sintese manual (nao-par)
    for b in bps_tr:
        if b.par_minimo_id is None and b.aridade >= 2:
            for dec_ood, chave in (("nao_respondível", "motivo_impossivel"), ("fora_escopo", "motivo_fora_escopo")):
                cods = [c.slots[chave] for c in b.componentes if c.decisao == dec_ood]
                assert len(set(cods)) >= min(len(cods), 3)

    # Prompt oculta cenario_canonico_id e so inclui data_referencia quando ha formato relativo
    bp_abs = next(
        b for b in bps_tr
        if all(c.slots.get("periodo_canonico", {}).get("formato") != "relativo" for c in b.componentes)
    )
    bp_rel = next(
        b for b in bps_tr
        if any(c.slots.get("periodo_canonico", {}).get("formato") == "relativo" for c in b.componentes)
    )
    prompt_abs = montar_prompt_lote_realizacao([bp_abs])
    prompt_rel = montar_prompt_lote_realizacao([bp_rel])
    assert "cenario_canonico_id" not in prompt_abs
    assert '"ano_referencia"' not in prompt_abs
    assert '"ano_referencia"' not in prompt_rel
    assert '"data_referencia"' not in prompt_abs
    assert '"data_referencia"' in prompt_rel

    # Ano solto 2020 passa em dev_cal_limiares, enquanto janeiro de 2020 continua bloqueado
    plano_lim = {"alocacoes": [{"decisao": "nao_respondível", "aridade": 1, "topologia": "unico", "v7_sintese": 6}]}
    bps_lim = gerar_blueprints_de_plano(papel="dev_cal_limiares", plano_papel=plano_lim, ancoras_manuais=por_papel["dev_cal_limiares"], seed=321)
    bp_lim_ood = next(b for b in bps_lim if not b.tem_historico)
    r_lim_2020 = processar_respostas_lote(
        [{"blueprint_id": bp_lim_ood.blueprint_id, "historico": [], "pergunta_marcada": "[[c0|Quantos moradores sem sintomas e sem teste tiveram dengue em 2020]]?", "evidencias_citadas": []}],
        mapa_blueprints={bp_lim_ood.blueprint_id: bp_lim_ood},
    )
    assert len(r_lim_2020["aprovados"]) == 1
    r_lim_jan = processar_respostas_lote(
        [{"blueprint_id": bp_lim_ood.blueprint_id, "historico": [], "pergunta_marcada": "[[c0|Quantos moradores sem sintomas tiveram dengue em janeiro de 2020]]?", "evidencias_citadas": []}],
        mapa_blueprints={bp_lim_ood.blueprint_id: bp_lim_ood},
    )
    assert "VAZAMENTO_TEMPORAL_PAPEL" in str(r_lim_jan["telemetria_estilo"]["motivos_por_estilo"])


def test_revisoes_prompt_implicita_e_alias_tb() -> None:
    from dataset_analitico.corpus.planejador_blueprints import BlueprintExemploV7
    from dataset_analitico.corpus.realizador import (
        _checar_modo_relacao_implicita,
        _texto_menciona_agravo,
        montar_prompt_lote_realizacao,
    )
    from dataset_analitico.corpus.recursos import AGRAVOS_POR_NOME

    # 1. Instrução no prompt sobre série semanal comparada ao ano anterior
    por_papel = particionar_paragrafos_manuais_por_papel()
    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    plano_dev = resolver_plano_testemunha_papel("dev_interno", desenho.particoes_planejadas["dev_interno"], desenho)
    bps = gerar_blueprints_de_plano(papel="dev_interno", plano_papel=plano_dev, ancoras_manuais=por_papel["dev_interno"])[:2]
    prompt = montar_prompt_lote_realizacao(bps)
    assert 'Ao usar `série semanal comparada ao ano anterior`, mantenha a expressão relativa "ao ano anterior" sem escrever explicitamente o número do ano anterior.' in prompt

    # 2. Normalização de acentos em _checar_modo_relacao_implicita
    bp_imp = BlueprintExemploV7(
        blueprint_id="bp_teste_imp",
        raiz_id="r1",
        cenario_canonico_id="c1",
        aridade=2,
        topologia="linear",
        modo_relacao="implicita",
        papel="treino",
        estilo="coloquial_tecnico",
        canal="pergunta_direta",
        densidade_slots="media",
        eh_ordem_reversa=False,
        tem_preambulo=False,
        tem_historico=False,
        decisao_indice="executar",
        componentes=(),
        familia_id="fam1",
        template_id="tpl1",
        data_referencia=None,
        par_minimo_id=None,
        origem_dado="sintetico",
    )
    assert _checar_modo_relacao_implicita(bp_imp, "Na sequência, veja os casos") == "CONECTIVO_EXPLICITO_EM_IMPLICITA"
    assert _checar_modo_relacao_implicita(bp_imp, "Na sequencia, veja os casos") == "CONECTIVO_EXPLICITO_EM_IMPLICITA"
    assert _checar_modo_relacao_implicita(bp_imp, "Em seguida, compare os dados") == "CONECTIVO_EXPLICITO_EM_IMPLICITA"
    assert _checar_modo_relacao_implicita(bp_imp, "A partir desse resultado, confira") == "CONECTIVO_EXPLICITO_EM_IMPLICITA"
    assert _checar_modo_relacao_implicita(bp_imp, "qual a incidência nesses casos?") is None

    # 3. Aceitar 'tb' para 'tuberculose pulmonar'
    ag_tb = AGRAVOS_POR_NOME["tuberculose pulmonar"]
    assert _texto_menciona_agravo("casos de tb no recife", ag_tb.aliases_busca, ag_tb.nome)
    assert _texto_menciona_agravo("notificações de TB em 2021", ag_tb.aliases_busca, ag_tb.nome)
    assert _texto_menciona_agravo("pacientes com tuberculose", ag_tb.aliases_busca, ag_tb.nome)
    assert not _texto_menciona_agravo("taxa de tba no município", ag_tb.aliases_busca, ag_tb.nome)


def test_blindagens_cache_estendido_revalidacao_cpu_e_particionamento_par_minimo(tmp_path: Path) -> None:
    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    por_papel = particionar_paragrafos_manuais_por_papel()
    plano_dev = resolver_plano_testemunha_papel("dev_interno", desenho.particoes_planejadas["dev_interno"], desenho)
    bps = gerar_blueprints_de_plano(papel="dev_interno", plano_papel=plano_dev, ancoras_manuais=por_papel["dev_interno"])

    # 1. Blindagem de partição atômica de pares mínimos
    par_id = next(b.par_minimo_id for b in bps if b.par_minimo_id is not None)
    membros = [b for b in bps if b.par_minimo_id == par_id]
    assert len(membros) == 2
    bp_a, bp_b = membros[0], membros[1]
    bp_solto = next(b for b in bps if b.par_minimo_id is None)

    # Cenário A: apenas bp_a está em ja_realizados_ids -> bp_a DEVE ser removido de vistos,
    # e ambos bp_a e bp_b devem ser agrupados juntos no mesmo lote.
    lotes_recuperados = preparar_lotes_realizacao([bp_a, bp_b, bp_solto], tamanho_lote=10, ja_realizados_ids={bp_a.blueprint_id})
    assert len(lotes_recuperados) == 1
    ids_lote = [b.blueprint_id for b in lotes_recuperados[0]]
    assert bp_a.blueprint_id in ids_lote
    assert bp_b.blueprint_id in ids_lote
    assert ids_lote.index(bp_b.blueprint_id) == ids_lote.index(bp_a.blueprint_id) + 1

    # Cenário B: ambos membros já realizados -> ambos são omitidos
    lotes_ambos = preparar_lotes_realizacao([bp_a, bp_b, bp_solto], tamanho_lote=10, ja_realizados_ids={bp_a.blueprint_id, bp_b.blueprint_id})
    assert len(lotes_ambos) == 1
    assert [b.blueprint_id for b in lotes_ambos[0]] == [bp_solto.blueprint_id]

    # Cenário C: membros do par não adjacentes na entrada com tamanho_lote restrito -> par agrupado atomicamente
    lotes_nao_adjacentes = preparar_lotes_realizacao([bp_a, bp_solto, bp_b], tamanho_lote=2)
    assert len(lotes_nao_adjacentes) == 2
    lote_par = next(l for l in lotes_nao_adjacentes if bp_a.blueprint_id in [b.blueprint_id for b in l])
    ids_lote_par = [b.blueprint_id for b in lote_par]
    assert bp_b.blueprint_id in ids_lote_par
    assert len(ids_lote_par) == 2

    # 2. Chave de cache estendida: spec_hash, prompt_hash e model_id
    mapa = {bp_a.blueprint_id: bp_a, bp_b.blueprint_id: bp_b}
    respostas = [
        {
            "blueprint_id": bp_a.blueprint_id,
            "historico": ["Contexto em São Luís."] if bp_a.tem_historico else [],
            "pergunta_marcada": " e ".join(f"[[{c.id}|{_texto_sintetico_comp(c, bp_a.blueprint_id)} no Maranhão]]" for c in bp_a.componentes) + "?",
            "evidencias_citadas": [int(c.slots["ancora_manual"]["idx_paragrafo"]) for c in bp_a.componentes if c.decisao == "documental" and "ancora_manual" in c.slots],
        },
        {
            "blueprint_id": bp_b.blueprint_id,
            "historico": ["Contexto em São Luís."] if bp_b.tem_historico else [],
            "pergunta_marcada": " e ".join(f"[[{c.id}|{_texto_sintetico_comp(c, bp_b.blueprint_id)} no Maranhão]]" for c in bp_b.componentes) + "?",
            "evidencias_citadas": [int(c.slots["ancora_manual"]["idx_paragrafo"]) for c in bp_b.componentes if c.decisao == "documental" and "ancora_manual" in c.slots],
        },
    ]
    proc = processar_respostas_lote(respostas, mapa_blueprints=mapa)
    assert len(proc["aprovados"]) == 2

    cache_file = tmp_path / "cache_blindagem.jsonl"
    salvar_cache_realizacoes_jsonl(cache_file, proc["aprovados"])

    # Verifica presença dos campos da chave estendida no JSONL
    linhas = cache_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(linhas) == 2
    for l in linhas:
        obj = json.loads(l)
        assert "spec_hash" in obj
        assert "prompt_hash" in obj
        assert "model_id" in obj
        assert obj["model_id"] == DEFAULT_MODEL_ID
        assert obj["prompt_hash"] == calcular_prompt_hash_instrucoes()

    # Sobrescrita explícita de model_id e prompt_hash no salvamento
    cache_custom = tmp_path / "cache_custom.jsonl"
    salvar_cache_realizacoes_jsonl(cache_custom, proc["aprovados"], model_id="custom-llm", prompt_hash="custom-prompt-sha")
    linhas_custom = cache_custom.read_text(encoding="utf-8").strip().splitlines()
    for l in linhas_custom:
        obj = json.loads(l)
        assert obj["model_id"] == "custom-llm"
        assert obj["prompt_hash"] == "custom-prompt-sha"

    # Mismatch de model_id -> cache miss
    carregado_outro_modelo = carregar_cache_realizacoes_jsonl(cache_file, mapa_blueprints=mapa, model_id="modelo-incompativel-xyz")
    assert carregado_outro_modelo == {}

    # Mismatch de prompt_hash -> cache miss
    carregado_outro_prompt = carregar_cache_realizacoes_jsonl(cache_file, mapa_blueprints=mapa, prompt_hash="prompt_hash_alterado_123")
    assert carregado_outro_prompt == {}

    # Carregamento padrão bem-sucedido
    carregado_ok = carregar_cache_realizacoes_jsonl(cache_file, mapa_blueprints=mapa)
    assert set(carregado_ok.keys()) == {bp_a.blueprint_id, bp_b.blueprint_id}

    # 3. Revalidação em CPU no carregamento
    # Modifica registro salvo para conter um vazamento lexical (São Paulo = proibido em dev_interno)
    reg_corrompido = dict(proc["aprovados"][0])
    reg_corrompido["pergunta_marcada"] = "[[c0|dados de dengue em São Paulo para teste]]?"
    cache_corrompido = tmp_path / "cache_corrompido.jsonl"
    salvar_cache_realizacoes_jsonl(cache_corrompido, [reg_corrompido])

    # Ao carregar, o validador CPU de vazamento lexical rejeita e descarta o item
    carregado_reval = carregar_cache_realizacoes_jsonl(cache_corrompido, mapa_blueprints=mapa)
    assert bp_a.blueprint_id not in carregado_reval


def test_patch_v4_catalogo_prompt_ufs_e_marcadores_dependencia() -> None:
    from dataset_analitico.corpus.realizador import (
        INSTRUCOES_BASE_PROMPT_REALIZACAO,
        VERSAO_SERIALIZACAO_SPEC,
        _RE_MARCADORES_DEPENDENCIA,
        _normalizar_frase,
    )
    from dataset_analitico.corpus.recursos import MOTIVOS_CLARIFICAR_CATALOGO

    mot_local = next(m for m in MOTIVOS_CLARIFICAR_CATALOGO if m.codigo == "premissa_local_conflitante")
    texto_mot = f"{mot_local.descricao} {' '.join(mot_local.leituras_possiveis)}".lower()
    assert "notificação" not in texto_mot
    assert "residência" not in texto_mot
    assert len(set(mot_local.leituras_possiveis)) == 2

    assert VERSAO_SERIALIZACAO_SPEC == "spec_prompt_v4"
    assert "Alagoas e no Sergipe" not in INSTRUCOES_BASE_PROMPT_REALIZACAO
    assert "zona urbana e estritamente rurais" not in INSTRUCOES_BASE_PROMPT_REALIZACAO
    assert "EQUILÍBRIO SINTÁTICO" in INSTRUCOES_BASE_PROMPT_REALIZACAO
    assert "indicador_vago" in INSTRUCOES_BASE_PROMPT_REALIZACAO

    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    por_papel = particionar_paragrafos_manuais_por_papel()
    plano_dev = resolver_plano_testemunha_papel("dev_interno", desenho.particoes_planejadas["dev_interno"], desenho)
    bps = gerar_blueprints_de_plano(papel="dev_interno", plano_papel=plano_dev, ancoras_manuais=por_papel["dev_interno"])[:2]
    prompt = montar_prompt_lote_realizacao(bps)
    assert "UFS AUTORIZADAS NESTE LOTE (dev_interno): MA, PB, AL, RO" in prompt
    assert "localidade_ambigua" in prompt

    # Contradição intra-papel aceita; cross-papel bloqueada
    assert detectar_vazamento_local_texto("casos em Chupinguaia, em Alagoas", "dev_interno") is None
    assert detectar_vazamento_local_texto("casos em Maceió, em Sergipe", "dev_interno") is not None

    frases_dep = (
        "para essa mesma enfermidade notificada",
        "quanto a esse agravo inicial",
        "confrontando ambos os cenários levantados",
        "relacionando essas duas situações apuradas",
        "frente às duas situações a seguir",
    )
    for frase in frases_dep:
        norm = _normalizar_frase(frase)
        assert any(r.search(norm) for r in _RE_MARCADORES_DEPENDENCIA), frase
    norm_coord = _normalizar_frase("e ademais veja os casos de dengue")
    assert not any(r.search(norm_coord) for r in _RE_MARCADORES_DEPENDENCIA)


def test_filtro_nivel1_nfc_historico_verificadores_parciais_e_nli_vazio() -> None:
    import unicodedata
    import pytest

    def _reg_simples(aid: str, *, pergunta: str, texto: str, decisao: str, historico: list[str] | None = None) -> dict[str, Any]:
        return {
            "blueprint_id": f"bp_{aid}",
            "evidencias_citadas": [],
            "anotacao": {
                "versao": "2.0.0",
                "id": aid,
                "familia_id": f"fam_{aid}",
                "entrada": {"pergunta": pergunta, "historico": historico or []},
                "componentes": [
                    {
                        "id": "c0",
                        "trecho": {"fonte": "pergunta", "inicio": 0, "fim": len(texto), "texto": texto},
                        "decisao": decisao,
                        "depende_de": [],
                    },
                ],
                "esclarecimento": None,
            },
        }

    # 1. NFD em historico reprova no Tier 1
    txt = "Total de notificações de dengue em 2024"
    reg_nfd = _reg_simples("nfd_hist", pergunta=f"{txt}?", texto=txt, decisao="executar", historico=[unicodedata.normalize("NFD", "Vigilância em São Luís")])
    aprov_nfd, quar_nfd = filtrar_nivel1_deterministico_e_local([reg_nfd])
    assert aprov_nfd == []
    assert len(quar_nfd) == 1
    assert quar_nfd[0]["motivo_quarentena"] == "fora_nfc"

    # 2. Subset parcial de verificadores documentais lança ValueError
    class _StubIndice:
        paragrafos: list[Any] = []
        descarregado = False

        def buscar_lote(self, textos: list[str], top_k: int = 3) -> list[list[dict[str, Any]]]:
            return [[{"idx": 1, "texto": "Critério laboratorial de dengue no guia."}] for _ in textos]

        def descarregar(self) -> None:
            self.descarregado = True

    class _StubCE:
        descarregado = False

        def pontuar_pares(self, pares: list[tuple[str, str]]) -> list[float]:
            return [0.10 for _ in pares]

        def descarregar(self) -> None:
            self.descarregado = True

    class _StubNLI:
        chamadas = 0

        def pontuar_pares(self, pares: list[tuple[str, str]]) -> list[dict[str, float]]:
            self.chamadas += 1
            return [{"entailment": 0.9} for _ in pares]

        def descarregar(self) -> None:
            pass

    with pytest.raises(ValueError, match="três verificadores documentais"):
        filtrar_nivel1_deterministico_e_local([], indice=_StubIndice())  # type: ignore[arg-type]

    # 3. Quando nenhum par passa limiar_b, NLI não é invocado com batch vazio e recursos são descarregados
    txt_doc = "Qual o critério de confirmação laboratorial de dengue segundo o guia"
    reg_doc = _reg_simples("doc_vazio", pergunta=f"{txt_doc}?", texto=txt_doc, decisao="documental")
    ind, ce, nli = _StubIndice(), _StubCE(), _StubNLI()
    aprov_doc, quar_doc = filtrar_nivel1_deterministico_e_local(
        [reg_doc],
        indice=ind,  # type: ignore[arg-type]
        modelo_b=ce,  # type: ignore[arg-type]
        modelo_nli=nli,  # type: ignore[arg-type]
        limiar_b=0.50,
    )
    assert aprov_doc == []
    assert len(quar_doc) == 1
    assert quar_doc[0]["motivo_quarentena"] == "doc_sem_sustentacao_manual"
    assert ind.descarregado is True
    assert ce.descarregado is True
    assert nli.chamadas == 0


def test_filtro_round_trip_v2_arestas_pares_e_exportacao_atomica(tmp_path: Path) -> None:
    from dataset_analitico.corpus.filtro_qualidade import exportar_quarentena_ambiguo

    prompt_rt = montar_prompt_round_trip(
        [{"anotacao": {"id": "rt_rubrica", "entrada": {"historico": [], "pergunta": "Teste"}, "componentes": [{"id": "c0", "trecho": {"texto": "Teste"}}]}}],
    )
    for marcador in ("DEFAULTÁVEIS", "indicador_vago", "escopo_comparacao_ambiguo", "ID_MUNICIP", "Ct", "GPS", "INSS", "estrela"):
        assert marcador in prompt_rt

    regs = [
        {
            "blueprint_id": "bp_par_a",
            "par_minimo_id": "pm_01",
            "anotacao": {
                "id": "v7_par_a",
                "componentes": [
                    {"id": "c0", "decisao": "executar", "depende_de": []},
                    {"id": "c1", "decisao": "documental", "depende_de": ["c0"]},
                ],
            },
        },
        {
            "blueprint_id": "bp_par_b",
            "par_minimo_id": "pm_01",
            "anotacao": {
                "id": "v7_par_b",
                "componentes": [{"id": "c0", "decisao": "executar", "depende_de": []}],
            },
        },
        {
            "blueprint_id": "bp_sem_julg",
            "par_minimo_id": None,
            "anotacao": {
                "id": "v7_sem_julg",
                "componentes": [{"id": "c0", "decisao": "executar", "depende_de": []}],
            },
        },
    ]
    julg = {
        # Decisão bate, mas depende_de malformado/divergente ("c0" em vez de ["c0"])
        "v7_par_a": {
            "id": "v7_par_a",
            "componentes": [
                {"id": "c0", "decisao": "executar", "depende_de": []},
                {"id": "c1", "decisao": "documental", "depende_de": "c0"},
            ],
        },
        "v7_par_b": {
            "id": "v7_par_b",
            "componentes": [{"id": "c0", "decisao": "executar", "depende_de": []}],
        },
    }

    # Modo retrocompatível (default)
    aprov_def, quar_def, res_def = avaliar_round_trip_nivel2(regs, julg)
    assert len(aprov_def) == 3
    assert quar_def == []
    assert res_def["sem_julgamento"] == 1
    assert res_def["concordancia_decisao"] == 1.0
    assert res_def["concordancia_arestas"] == 0.5
    assert res_def["divergencias_arestas_ids"] == ["v7_par_a"]

    # Modo estrito: quarentena aresta divergente + propaga ao parceiro do par mínimo
    aprov_est, quar_est, res_est = avaliar_round_trip_nivel2(
        regs,
        julg,
        rejeitar_divergencia_arestas=True,
        propagar_pares_minimos=True,
    )
    assert [r["blueprint_id"] for r in aprov_est] == ["bp_sem_julg"]
    assert {r["blueprint_id"]: r["motivo_quarentena"] for r in quar_est} == {
        "bp_par_a": "round_trip_divergencia_arestas",
        "bp_par_b": "par_minimo_incompleto",
    }
    assert res_est["rejeitados_round_trip"] == 2

    # Exportação atômica e ordenada deterministicamente por id
    out_q = tmp_path / "conjunto_ambiguo_v7.jsonl"
    exportar_quarentena_ambiguo(out_q, list(reversed(quar_est)))
    linhas = [json.loads(ln) for ln in out_q.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [ln["anotacao"]["id"] for ln in linhas] == ["v7_par_a", "v7_par_b"]
    assert list(tmp_path.glob("*.tmp")) == []


def test_anacronismo_covid_reversa_dag_e_deduplicacao_evidencias() -> None:
    from datetime import date
    import random
    import pytest
    from dataset_analitico.corpus.planejador_blueprints import (
        _sortear_reversa,
    )
    from dataset_analitico.corpus.realizador import (
        ConfigValidacaoRealizacao,
        _checar_evidencias_blueprint,
        _checar_executar,
    )
    from dataset_analitico.corpus.recursos import (
        ValidadoresRecursos,
        combinacao_executar_compativel,
    )

    # 1. Anacronismo COVID bloqueado no sorteio e na validação estática
    sg_vac = "pacientes vacinados contra COVID-19"
    ok_2020, mot_2020 = combinacao_executar_compativel("COVID-19", "total absoluto de notificações", subgrupo=sg_vac, inicio_periodo=date(2020, 5, 1))
    assert not ok_2020
    assert "anacrônico" in str(mot_2020)

    ok_2021, mot_2021 = combinacao_executar_compativel("COVID-19", "total absoluto de notificações", subgrupo=sg_vac, inicio_periodo=date(2021, 2, 1))
    assert ok_2021
    assert mot_2021 is None

    with pytest.raises(ValueError, match="anacrônico"):
        ValidadoresRecursos.validar_slots_semantica(
            {
                "decisao": "executar",
                "densidade_slots": "completa",
                "agravo": "COVID-19",
                "metrica": "total absoluto de notificações",
                "subgrupo": sg_vac,
                "local": "Recife",
                "periodo": "maio de 2020",
                "periodo_canonico": {"inicio": "2020-05-01", "fim": "2020-05-31"},
            },
            papel="dev_cal_limiares",
        )

    # 2. Deduplicação em evidências citadas
    class _MockBP:
        componentes = [
            type("Comp", (), {"decisao": "documental", "slots": {"ancora_manual": {"idx_paragrafo": 7468}}})(),
        ]
    err_ev, ev_dedup = _checar_evidencias_blueprint([7468, 7468], _MockBP())  # type: ignore[arg-type]
    assert err_ev is None
    assert ev_dedup == [7468]

    # 3. Trava de reversão em topologia convergente com documental
    deps_conv = [[], [], ["c0", "c1"]]
    proibir_conv = not any(0 < len(d) < 2 for d in deps_conv)
    assert proibir_conv is True
    # _sortear_reversa com proibir=True não sorteia reversa
    assert _sortear_reversa(3, True, "explicita", 1.0, random.Random(42), proibir=True) is False

    # 4. _checar_executar valida período/local no filho quando o pai não os fornece
    class _CompPai:
        id = "c0"
        decisao = "documental"
        slots = {"decisao": "documental", "agravo": "dengue"}

    class _CompFilho:
        id = "c1"
        decisao = "executar"
        depende_de = ["c0"]
        slots = {
            "decisao": "executar",
            "agravo": "dengue",
            "metrica": "número de óbitos confirmados",
            "local": "Recife",
            "periodo": "em 2023",
        }
        class trecho:
            texto = "qual o número de óbitos confirmados de dengue em Recife?"

    class _MockBPComplexo:
        aridade = 2
        tem_historico = False
        componentes = [_CompPai(), _CompFilho()]

    class _MockAnot:
        class entrada:
            historico = []
            pergunta = ""

    cfg = ConfigValidacaoRealizacao(slots_presenca_obrigatoria=("agravo", "metrica", "periodo", "local"))
    # Filho sem menção temporal no texto é rejeitado mesmo tendo depende_de=['c0'] porque o pai não tem período
    err_exec = _checar_executar(_MockBPComplexo(), _CompFilho(), _CompFilho.slots, cfg, _MockAnot())  # type: ignore[arg-type]
    assert err_exec == "SLOT_PERIODO_AUSENTE_TEXTO"


def test_blindagens_v119_par_arbovirose_metarotulo_agravo_e_periodo() -> None:
    from dataset_analitico.corpus.planejador_blueprints import BlueprintComponenteV7, BlueprintExemploV7
    from dataset_analitico.corpus.realizador import CONFIG_VALIDACAO_PILOTO
    from dataset_analitico.corpus.recursos import AncoraDocumental

    # 1. Par mínimo com pool exclusivamente de arbovirose não sorteia bairro nem levanta ValueError
    anc_dengue = [
        AncoraDocumental(
            ancora_id=f"anc_d_{i}",
            idx_paragrafo=900 + i,
            fonte_id="gvs_v2_2024",
            sha256_fonte="a" * 64,
            secao="Dengue",
            secao_canonica="dengue",
            familia_documental=f"fam_d_{i}",
            agravos_compativeis=("dengue",),
            tema_documental="Dengue",
            linha_inicio=10,
            texto="Conduta técnica para investigação de óbitos por dengue.",
            papel_destino="dev_interno",
        )
        for i in range(6)
    ]
    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    plano_dev = resolver_plano_testemunha_papel("dev_interno", desenho.particoes_planejadas["dev_interno"], desenho)
    bps_dengue = gerar_blueprints_de_plano(papel="dev_interno", plano_papel=plano_dev, ancoras_manuais=anc_dengue, seed=77)
    assert len(bps_dengue) == 150

    def _bp_simples(
        bid: str,
        *,
        decisao: str,
        slots: dict[str, Any],
        tem_historico: bool = False,
        estilo: str = "coloquial_tecnico",
    ) -> BlueprintExemploV7:
        return BlueprintExemploV7(
            blueprint_id=bid,
            papel="dev_interno",
            familia_id=f"fam_{bid}",
            raiz_id=f"rz_{bid}",
            template_id=f"tpl_{bid}",
            cenario_canonico_id="cen_teste",
            decisao_indice=decisao,
            aridade=1,
            topologia="unico",
            estilo=estilo,
            canal="chat_tecnico_vigilancia",
            densidade_slots="media",
            data_referencia="2024-03-23",
            tem_preambulo=False,
            tem_historico=tem_historico,
            modo_relacao=None,
            eh_ordem_reversa=False,
            par_minimo_id=None,
            origem_dado="v7_sintese_manual",
            componentes=[
                BlueprintComponenteV7(
                    id="c0",
                    decisao=decisao,
                    depende_de=[],
                    ordem_discurso=0,
                    tem_anafora=False,
                    slots=slots,
                ),
            ],
        )

    # 2. Bloqueio de meta-rótulos CLAMBER e jargão determinístico OOD
    bp_clar = _bp_simples(
        "bp_t_meta",
        decisao="clarificar",
        slots={
            "decisao": "clarificar",
            "tipo_ambiguidade": "ausencia_slot",
            "motivo_ambiguo": "periodo_indefinido",
            "slot_ausente_ou_ambiguo": "periodo",
            "agravo": "dengue",
            "metrica": "total absoluto de notificações",
            "local": "Alagoas",
        },
    )
    r_meta = processar_respostas_lote(
        [{"blueprint_id": bp_clar.blueprint_id, "historico": [], "pergunta_marcada": "[[c0|total de notificações de dengue em Alagoas sem recorte de período]]?", "evidencias_citadas": []}],
        mapa_blueprints={bp_clar.blueprint_id: bp_clar},
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert "METAROTULO_OU_JARGAO_PROIBIDO" in r_meta["telemetria_estilo"]["motivos_por_estilo"][bp_clar.estilo]

    bp_ood = _bp_simples(
        "bp_t_jarg",
        decisao="nao_respondível",
        slots={
            "decisao": "nao_respondível",
            "agravo": "dengue",
            "motivo_impossivel": "projecao_futura_deterministica",
            "descricao_motivo": "previsão determinística exata de casos ou óbitos para 2028 sem série futura observada",
        },
    )
    r_jarg = processar_respostas_lote(
        [{"blueprint_id": bp_ood.blueprint_id, "historico": [], "pergunta_marcada": "[[c0|Qual a previsão determinística de casos de dengue para 2028]]?", "evidencias_citadas": []}],
        mapa_blueprints={bp_ood.blueprint_id: bp_ood},
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert "METAROTULO_OU_JARGAO_PROIBIDO" in r_jarg["telemetria_estilo"]["motivos_por_estilo"][bp_ood.estilo]

    # 3. Bloqueio de substituição de agravo e liberação de elipse com histórico em não-executar
    bp_fe = _bp_simples(
        "bp_t_ag",
        decisao="fora_escopo",
        slots={"decisao": "fora_escopo", "agravo": "Zika", "motivo_fora_escopo": "nexo_causal_comprovacao"},
        tem_historico=True,
        estilo="indireto_eliptico_historico",
    )
    r_ag_div = processar_respostas_lote(
        [{"blueprint_id": bp_fe.blueprint_id, "historico": ["Monitoramento de Zika no município."], "pergunta_marcada": "[[c0|Ateste se a tuberculose pulmonar causou diretamente o óbito]]?", "evidencias_citadas": []}],
        mapa_blueprints={bp_fe.blueprint_id: bp_fe},
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert "AGRAVO_DIVERGENTE_BLUEPRINT" in r_ag_div["telemetria_estilo"]["motivos_por_estilo"][bp_fe.estilo]

    r_ag_elip_ok = processar_respostas_lote(
        [{"blueprint_id": bp_fe.blueprint_id, "historico": ["Monitoramento de Zika no município."], "pergunta_marcada": "[[c0|Ateste se esse agravo causou diretamente o óbito]]?", "evidencias_citadas": []}],
        mapa_blueprints={bp_fe.blueprint_id: bp_fe},
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert len(r_ag_elip_ok["aprovados"]) == 1

    # 4. Fidelidade temporal ao periodo_canonico (mes_isolado e se_faixa)
    bp_mes = _bp_simples(
        "bp_t_mes",
        decisao="executar",
        slots={
            "decisao": "executar",
            "agravo": "febre amarela",
            "metrica": "número de óbitos confirmados",
            "local": "Alagoas",
            "periodo": "outubro de 2023",
            "periodo_canonico": {"inicio": "2023-10-01", "fim": "2023-10-31", "formato": "mes_isolado", "texto": "outubro de 2023"},
        },
    )
    r_mes_div = processar_respostas_lote(
        [{"blueprint_id": bp_mes.blueprint_id, "historico": [], "pergunta_marcada": "[[c0|Óbitos confirmados de febre amarela em Alagoas em fevereiro de 2024]]?", "evidencias_citadas": []}],
        mapa_blueprints={bp_mes.blueprint_id: bp_mes},
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert "SLOT_PERIODO_DIVERGENTE_BLUEPRINT" in r_mes_div["telemetria_estilo"]["motivos_por_estilo"][bp_mes.estilo]

    bp_se = _bp_simples(
        "bp_t_se",
        decisao="executar",
        slots={
            "decisao": "executar",
            "agravo": "dengue",
            "metrica": "número de óbitos confirmados",
            "local": "Alagoas",
            "periodo": "SE 38 a 39 de 2023",
            "periodo_canonico": {"inicio": "2023-09-17", "fim": "2023-09-30", "formato": "se_faixa", "texto": "SE 38 a 39 de 2023"},
        },
    )
    r_se_div = processar_respostas_lote(
        [{"blueprint_id": bp_se.blueprint_id, "historico": [], "pergunta_marcada": "[[c0|Óbitos confirmados de dengue em Alagoas no 4º trimestre de 2023]]?", "evidencias_citadas": []}],
        mapa_blueprints={bp_se.blueprint_id: bp_se},
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert "SLOT_PERIODO_DIVERGENTE_BLUEPRINT" in r_se_div["telemetria_estilo"]["motivos_por_estilo"][bp_se.estilo]
    r_se_ok = processar_respostas_lote(
        [{"blueprint_id": bp_se.blueprint_id, "historico": [], "pergunta_marcada": "[[c0|Óbitos confirmados de dengue em Alagoas entre as SE 38 e 39 de 2023]]?", "evidencias_citadas": []}],
        mapa_blueprints={bp_se.blueprint_id: bp_se},
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert len(r_se_ok["aprovados"]) == 1


def test_periodo_numerico_mm_aaaa_com_espaco() -> None:
    from types import SimpleNamespace
    from dataset_analitico.corpus.realizador import (
        _checar_fidelidade_agravo_componente,
        _normalizar_frase,
        _periodo_compativel_com_slot,
    )

    p_mes = {"inicio": "2023-08-01", "fim": "2023-08-31", "formato": "mes_isolado", "texto": "agosto de 2023"}
    for ok_txt in ("casos em 08/2023", "casos em 8/2023", "em (08/2023)", "casos em agosto/2023"):
        assert _periodo_compativel_com_slot(p_mes, ok_txt, _normalizar_frase(ok_txt)) is True, ok_txt
    for bad_txt in ("casos em 18/2023", "8 casos em 2023"):
        assert _periodo_compativel_com_slot(p_mes, bad_txt, _normalizar_frase(bad_txt)) is False, bad_txt

    p_dd = {"inicio": "2023-08-01", "fim": "2023-08-15", "formato": "dd_mm", "texto": "de 01/08/2023 a 15/08/2023"}
    txt_dd_ok = "dengue de 1º a 15 de agosto de 2023"
    txt_dd_sem_ano = "dengue de 1º a 15 de agosto"
    assert _periodo_compativel_com_slot(p_dd, txt_dd_ok, _normalizar_frase(txt_dd_ok)) is True
    assert _periodo_compativel_com_slot(p_dd, txt_dd_sem_ano, _normalizar_frase(txt_dd_sem_ano)) is False

    comp_fora = SimpleNamespace(
        decisao="fora_escopo",
        trecho=SimpleNamespace(texto="qual a previsão do tempo para amanhã?"),
    )
    assert (
        _checar_fidelidade_agravo_componente(
            None,  # type: ignore[arg-type]
            comp_fora,
            {"decisao": "fora_escopo", "motivo_fora_escopo": "assunto_fora_saude_publica"},
            set(),
            None,
        )
        is None
    )


def test_catafora_agravo_ordem_reversa_e_protecao_troca() -> None:
    from dataset_analitico.corpus.planejador_blueprints import BlueprintComponenteV7, BlueprintExemploV7
    from dataset_analitico.corpus.realizador import CONFIG_VALIDACAO_PILOTO, processar_respostas_lote

    def _bp_catafora(*, eh_ordem_reversa: bool) -> BlueprintExemploV7:
        return BlueprintExemploV7(
            blueprint_id="bp_t_cat" if eh_ordem_reversa else "bp_t_dir",
            papel="dev_interno",
            familia_id="fam_t_cat",
            raiz_id="rz_t_cat",
            template_id="tpl_t_cat",
            cenario_canonico_id="cen_t_cat",
            decisao_indice="nao_respondível",
            aridade=3,
            topologia="convergente",
            estilo="telegrafico_chat",
            canal="whatsapp_plantao",
            densidade_slots="media",
            data_referencia="2024-03-23",
            tem_preambulo=False,
            tem_historico=False,
            modo_relacao="explicita",
            eh_ordem_reversa=eh_ordem_reversa,
            par_minimo_id=None,
            origem_dado="v7_sintese_manual",
            componentes=[
                BlueprintComponenteV7(
                    id="c0",
                    decisao="nao_respondível",
                    depende_de=[],
                    ordem_discurso=1 if eh_ordem_reversa else 0,
                    tem_anafora=False,
                    slots={
                        "decisao": "nao_respondível",
                        "motivo_impossivel": "populacao_oculta_nao_testada",
                        "descricao_motivo": "casos assintomáticos não testados",
                        "agravo": "sarampo",
                    },
                ),
                BlueprintComponenteV7(
                    id="c1",
                    decisao="nao_respondível",
                    depende_de=[],
                    ordem_discurso=2 if eh_ordem_reversa else 1,
                    tem_anafora=False,
                    slots={
                        "decisao": "nao_respondível",
                        "motivo_impossivel": "projecao_futura_deterministica",
                        "descricao_motivo": "estimativa exata de infectados para 2028",
                        "agravo": "sarampo",
                    },
                ),
                BlueprintComponenteV7(
                    id="c2",
                    decisao="executar",
                    depende_de=["c0", "c1"],
                    ordem_discurso=0 if eh_ordem_reversa else 2,
                    tem_anafora=True,
                    slots={
                        "decisao": "executar",
                        "agravo": "sarampo",
                        "metrica": "número de óbitos confirmados",
                        "periodo": "outubro de 2023",
                        "periodo_canonico": {
                            "inicio": "2023-10-01",
                            "fim": "2023-10-31",
                            "formato": "mes_isolado",
                            "texto": "outubro de 2023",
                        },
                        "local": "bairro Vila Angélica, em Timon",
                        "uf_local": "MA",
                        "granularidade_local": "bairro_municipio",
                    },
                ),
            ],
        )

    bp_rev = _bp_catafora(eh_ordem_reversa=True)

    # 1. Ordem reversa válida: c2 (primeiro no discurso) explicita sarampo; c0 e c1 seguem por catáfora
    r_ok = processar_respostas_lote(
        [
            {
                "blueprint_id": bp_rev.blueprint_id,
                "historico": [],
                "pergunta_marcada": (
                    "[[c2|óbitos confirmados por sarampo no bairro Vila Angélica em Timon em outubro de 2023]], "
                    "considerando [[c0|infectados assintomáticos que não foram testados]] e "
                    "[[c1|o número exato de casos previstos para 2028]]."
                ),
                "evidencias_citadas": [],
            },
        ],
        mapa_blueprints={bp_rev.blueprint_id: bp_rev},
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert len(r_ok["aprovados"]) == 1

    # 2. Mesmo em ordem reversa, troca de agravo em c0 continua bloqueada
    r_troca = processar_respostas_lote(
        [
            {
                "blueprint_id": bp_rev.blueprint_id,
                "historico": [],
                "pergunta_marcada": (
                    "[[c2|óbitos confirmados por sarampo no bairro Vila Angélica em Timon em outubro de 2023]], "
                    "considerando [[c0|assintomáticos de dengue não testados]] e "
                    "[[c1|o número exato de casos previstos para 2028]]."
                ),
                "evidencias_citadas": [],
            },
        ],
        mapa_blueprints={bp_rev.blueprint_id: bp_rev},
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert "AGRAVO_DIVERGENTE_BLUEPRINT" in r_troca["telemetria_estilo"]["motivos_por_estilo"][bp_rev.estilo]

    # 3. Se c2 também omite o agravo, c0/c1 sem agravo seguem rejeitados
    r_sem_ag = processar_respostas_lote(
        [
            {
                "blueprint_id": bp_rev.blueprint_id,
                "historico": [],
                "pergunta_marcada": (
                    "[[c2|óbitos confirmados no bairro Vila Angélica em Timon em outubro de 2023]], "
                    "considerando [[c0|infectados assintomáticos que não foram testados]] e "
                    "[[c1|o número exato de casos previstos para 2028]]."
                ),
                "evidencias_citadas": [],
            },
        ],
        mapa_blueprints={bp_rev.blueprint_id: bp_rev},
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert "SLOT_OBRIGATORIO_AUSENTE_TEXTO" in r_sem_ag["telemetria_estilo"]["motivos_por_estilo"][bp_rev.estilo]

    # 4. Sem ordem reversa, componente inicial sem agravo continua rejeitado
    bp_dir = _bp_catafora(eh_ordem_reversa=False)
    r_dir = processar_respostas_lote(
        [
            {
                "blueprint_id": bp_dir.blueprint_id,
                "historico": [],
                "pergunta_marcada": (
                    "[[c0|infectados assintomáticos que não foram testados]], "
                    "[[c1|o número exato de casos previstos para 2028]] e, considerando ambos, "
                    "[[c2|óbitos confirmados por sarampo no bairro Vila Angélica em Timon em outubro de 2023]]."
                ),
                "evidencias_citadas": [],
            },
        ],
        mapa_blueprints={bp_dir.blueprint_id: bp_dir},
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert "SLOT_OBRIGATORIO_AUSENTE_TEXTO" in r_dir["telemetria_estilo"]["motivos_por_estilo"][bp_dir.estilo]


def test_rubrica_round_trip_cobre_todas_metricas_execucao() -> None:
    from dataset_analitico.corpus.recursos import METRICAS_EXECUCAO

    prompt_rt = montar_prompt_round_trip(
        [
            {
                "anotacao": {
                    "id": "v7_rt_metricas",
                    "entrada": {"historico": [], "pergunta": "Teste"},
                    "componentes": [{"id": "c0", "trecho": {"texto": "Teste"}}],
                },
            },
        ],
    )
    for metrica in METRICAS_EXECUCAO:
        assert metrica in prompt_rt, f"Métrica ausente da rubrica Round-Trip: {metrica}"


def test_auditoria_filtro_qualidade_fail_closed_contexto_doc_e_validacoes_rt() -> None:
    # 1. Fail-closed em avaliar_round_trip_nivel2 quando exigir_julgamento_completo=True (Fix 1.1)
    regs_sem = [
        {
            "blueprint_id": "bp_par_1",
            "par_minimo_id": "pm_1",
            "anotacao": {"id": "v7_1", "componentes": [{"id": "c0", "decisao": "executar", "depende_de": []}]},
        },
        {
            "blueprint_id": "bp_par_2",
            "par_minimo_id": "pm_1",
            "anotacao": {"id": "v7_2", "componentes": [{"id": "c0", "decisao": "documental", "depende_de": []}]},
        },
    ]
    aprov_sj, quar_sj, res_sj = avaliar_round_trip_nivel2(
        regs_sem,
        {},
        rejeitar_divergencia_arestas=True,
        propagar_pares_minimos=True,
        exigir_julgamento_completo=True,
    )
    assert aprov_sj == []
    assert len(quar_sj) == 2
    assert res_sj["concordancia_decisao"] == 0.0
    assert res_sj["motivos"]["round_trip_sem_julgamento"] == 2

    # 2. _avaliar_item_round_trip rejeita duplicatas de id e componentes inválidos
    aprov_dup, quar_dup, _res_dup = avaliar_round_trip_nivel2(
        [regs_sem[0]],
        {
            "v7_1": {
                "id": "v7_1",
                "componentes": [
                    {"id": "c0", "decisao": "executar", "depende_de": []},
                    {"id": "c0", "decisao": "executar", "depende_de": []},
                ],
            },
        },
        exigir_julgamento_completo=True,
    )
    assert aprov_dup == [] and len(quar_dup) == 1

    # 3. descartar_pares_orfaos=True remove metade sobrevivente de par mínimo no Tier 1 e Tier 2
    txt_o = "Casos de dengue em Alagoas em 2023"
    reg_orfao = {
        "blueprint_id": "bp_orfao",
        "par_minimo_id": "pm_orfao",
        "anotacao": {
            "versao": "2.0.0",
            "id": "v7_orfao",
            "familia_id": "fam_orfao",
            "entrada": {"pergunta": txt_o, "historico": []},
            "componentes": [
                {
                    "id": "c0",
                    "trecho": {"fonte": "pergunta", "inicio": 0, "fim": len(txt_o), "texto": txt_o},
                    "decisao": "executar",
                    "depende_de": [],
                },
            ],
            "esclarecimento": None,
        },
    }
    ap_o, qu_o = filtrar_nivel1_deterministico_e_local([reg_orfao], descartar_pares_orfaos=True)
    assert ap_o == [] and qu_o[0]["motivo_quarentena"] == "par_minimo_incompleto"

    # 4. Contexto de historico e pai depende_de destrava documental elíptico no Tier 1 (Fix 2.7)
    class _IdxDoc:
        paragrafos: list[Any] = []

        def buscar_lote(self, textos: list[str], top_k: int = 3) -> list[list[dict[str, Any]]]:
            return [[{"idx": 7850, "texto": "O VSR possui dois subtipos principais A e B."}] for _ in textos]

        def descarregar(self) -> None:
            pass

    class _CeDoc:
        def pontuar_pares(self, pares: list[tuple[str, str]]) -> list[float]:
            return [0.95 if "vsr" in q.lower() else 0.01 for q, _ in pares]

        def descarregar(self) -> None:
            pass

    class _NliDoc:
        def pontuar_pares(self, pares: list[tuple[str, str]]) -> list[dict[str, float]]:
            return [{"entailment": 0.85} for _ in pares]

        def descarregar(self) -> None:
            pass

    span_doc = "Detalhe os subtipos desse vírus"
    reg_doc_ctx = {
        "blueprint_id": "bp_doc_ctx",
        "evidencias_citadas": [7850],
        "anotacao": {
            "versao": "2.0.0",
            "id": "v7_doc_ctx",
            "familia_id": "fam_doc_ctx",
            "entrada": {"pergunta": f"{span_doc}?", "historico": ["Boletim de VSR no Maranhão."]},
            "componentes": [
                {
                    "id": "c0",
                    "trecho": {"fonte": "pergunta", "inicio": 0, "fim": len(span_doc), "texto": span_doc},
                    "decisao": "documental",
                    "depende_de": [],
                },
            ],
            "esclarecimento": None,
        },
    }
    ap_ctx, qu_ctx = filtrar_nivel1_deterministico_e_local(
        [reg_doc_ctx],
        indice=_IdxDoc(),  # type: ignore[arg-type]
        modelo_b=_CeDoc(),  # type: ignore[arg-type]
        modelo_nli=_NliDoc(),  # type: ignore[arg-type]
    )
    assert len(ap_ctx) == 1 and qu_ctx == []
    assert "premissa_faixa_conflitante" in montar_prompt_round_trip([reg_doc_ctx])


def test_auditoria_etapa2_validadores_slot_local_tempo_dag_e_agravo() -> None:
    from types import SimpleNamespace

    from dataset_analitico.corpus.planejador_blueprints import BlueprintComponenteV7, BlueprintExemploV7
    from dataset_analitico.corpus.realizador import (
        CONFIG_VALIDACAO_PILOTO,
        _checar_clarificar_ausencia,
        _checar_executar,
        _checar_fidelidade_agravo_componente,
        _checar_local_presente,
        _checar_modo_relacao_estrutural,
        _checar_ordem_discurso,
        _checar_se_faixa_slot,
        _checar_slots_pos_llm,
        _checar_substituicao_agravo_span,
        _checar_trim_sem_slot,
        _mes_presente_no_texto,
        _normalizar_frase,
        _periodo_compativel_com_slot,
        _slot_ja_introduzido_catafora_reversa,
        _slots_herdados_componente,
    )
    from dataset_analitico.corpus.recursos import detectar_qualquer_local_texto

    def _comp_anot(
        cid: str,
        decisao: str,
        texto: str,
        inicio: int | None = 0,
        fim: int | None = None,
        *,
        fonte: str = "pergunta",
        depende_de: list[str] | None = None,
    ) -> Any:
        return SimpleNamespace(
            id=cid,
            decisao=decisao,
            depende_de=list(depende_de or []),
            trecho=SimpleNamespace(
                fonte=fonte,
                inicio=inicio,
                fim=(len(texto) if (fim is None and inicio is not None) else fim),
                texto=texto,
            ),
        )

    def _bp_multi(
        comps: list[BlueprintComponenteV7],
        *,
        tem_historico: bool = False,
        modo_relacao: str | None = "explicita",
        eh_ordem_reversa: bool = False,
    ) -> BlueprintExemploV7:
        return BlueprintExemploV7(
            blueprint_id="bp_test_etapa2",
            papel="dev_interno",
            familia_id="fam_etapa2",
            raiz_id="raiz_etapa2",
            template_id="tpl_etapa2",
            cenario_canonico_id="cen_etapa2",
            decisao_indice="misto",
            aridade=len(comps),
            topologia="misto" if len(comps) >= 3 else ("linear" if len(comps) == 2 else "unico"),
            estilo="coloquial_tecnico",
            canal="chat",
            densidade_slots="media",
            data_referencia="2024-03-23",
            tem_preambulo=False,
            tem_historico=tem_historico,
            modo_relacao=modo_relacao,
            eh_ordem_reversa=eh_ordem_reversa,
            par_minimo_id=None,
            origem_dado="sinan",
            componentes=comps,
        )

    # 1.3: Herança transitiva em 2 saltos e bloqueio de bypass quando filho diverge do pai
    bp_her = _bp_multi([
        BlueprintComponenteV7(
            id="c0",
            decisao="executar",
            depende_de=[],
            ordem_discurso=0,
            tem_anafora=False,
            slots={
                "agravo": "dengue",
                "metrica": "total absoluto de notificações",
                "subgrupo": "pessoas do sexo feminino",
                "periodo": "em 2023",
                "periodo_canonico": {"formato": "ano", "inicio": "2023-01-01", "fim": "2023-12-31"},
            },
        ),
        BlueprintComponenteV7(
            id="c1",
            decisao="executar",
            depende_de=["c0"],
            ordem_discurso=1,
            tem_anafora=True,
            slots={
                "agravo": "dengue",
                "metrica": "número de óbitos confirmados",
                "subgrupo": "crianças menores de 5 anos",
            },
        ),
        BlueprintComponenteV7(
            id="c2",
            decisao="executar",
            depende_de=["c1"],
            ordem_discurso=2,
            tem_anafora=True,
            slots={
                "agravo": "dengue",
                "metrica": "taxa de mortalidade por 100 mil habitantes",
                "periodo": "em 2023",
                "periodo_canonico": {"formato": "ano", "inicio": "2023-01-01", "fim": "2023-12-31"},
            },
        ),
    ])
    c0_a = _comp_anot("c0", "executar", "total de casos de dengue em mulheres em 2023")
    c1_a = _comp_anot("c1", "executar", "quantos óbitos por esse agravo", depende_de=["c0"])
    c2_a = _comp_anot("c2", "executar", "qual a mortalidade desse grupo", depende_de=["c1"])
    assert "subgrupo" not in _slots_herdados_componente(bp_her, c1_a)
    assert {"agravo", "periodo"}.issubset(_slots_herdados_componente(bp_her, c2_a))
    anot_her = SimpleNamespace(entrada=SimpleNamespace(pergunta="", historico=[]), componentes=[c0_a, c1_a, c2_a])
    assert _checar_executar(bp_her, c1_a, bp_her.componentes[1].slots, CONFIG_VALIDACAO_PILOTO, anot_her) == "SLOT_SUBGRUPO_AUSENTE_TEXTO"
    assert _checar_slots_pos_llm(bp_her, anot_her, CONFIG_VALIDACAO_PILOTO) == "SLOT_SUBGRUPO_AUSENTE_TEXTO"

    # 2.1: detectar_qualquer_local_texto + referente_*_sem_ancora com histórico + _RE_PERIODO_EXPLICITO_CLAR + guarda SE
    assert detectar_qualquer_local_texto("em Mossoró") == "mossoro"
    assert detectar_qualquer_local_texto("no bairro Nova Betânia") == "bairro nova betania"
    assert detectar_qualquer_local_texto("município de saúde") == "saude"
    assert detectar_qualquer_local_texto("casos em saúde pública") is None
    assert detectar_qualquer_local_texto("em progresso") is None

    bp_ref_loc = _bp_multi(
        [
            BlueprintComponenteV7(
                id="c0",
                decisao="clarificar",
                depende_de=[],
                ordem_discurso=0,
                tem_anafora=False,
                slots={
                    "tipo_ambiguidade": "referencia_ambigua",
                    "motivo_ambiguo": "referente_local_sem_ancora",
                    "slot_ausente_ou_ambiguo": "local",
                    "agravo": "chikungunya",
                },
            ),
        ],
        tem_historico=True,
        modo_relacao=None,
    )
    anot_vaz_hist = SimpleNamespace(
        entrada=SimpleNamespace(
            pergunta="quantos casos de chikungunya tivemos lá em 2023?",
            historico=["Estávamos vendo os casos em Mossoró ontem."],
        ),
        componentes=[_comp_anot("c0", "clarificar", "quantos casos de chikungunya tivemos lá em 2023?")],
    )
    assert _checar_slots_pos_llm(bp_ref_loc, anot_vaz_hist, CONFIG_VALIDACAO_PILOTO) == "SLOT_AUSENTE_PREENCHIDO_CLARIFICAR"

    anot_se_ok = SimpleNamespace(
        entrada=SimpleNamespace(
            pergunta="Como ficou a distribuição por faixa etária da chikungunya lá na SE 10 de 2024?",
            historico=[],
        ),
        componentes=[_comp_anot("c0", "clarificar", "Como ficou a distribuição por faixa etária da chikungunya lá na SE 10 de 2024")],
    )
    bp_ref_loc_sem_hist = _bp_multi(bp_ref_loc.componentes, tem_historico=False, modo_relacao=None)
    assert _checar_slots_pos_llm(bp_ref_loc_sem_hist, anot_se_ok, CONFIG_VALIDACAO_PILOTO) is None

    for txt_p in ("quantos casos no 2° trimestre?", "e os casos durante outubro?"):
        assert (
            _checar_clarificar_ausencia(
                bp_ref_loc_sem_hist,
                _comp_anot("c0", "clarificar", txt_p),
                {"slot_ausente_ou_ambiguo": "periodo"},
                CONFIG_VALIDACAO_PILOTO,
                SimpleNamespace(entrada=SimpleNamespace(pergunta=txt_p, historico=[])),
            )
            == "SLOT_AUSENTE_PREENCHIDO_CLARIFICAR"
        )

    # 2.3: UF estrita e bairro/município sem falso positivo em 'solicita-se'/'SE 05'
    slots_se = {"local": "Sergipe", "uf_local": "SE", "granularidade_local": "estado"}
    for falso_raw in ("solicita-se dados", "SOLICITA-SE casos", "na SE 05", "na SE 10", "SE-05 casos"):
        assert not _checar_local_presente(slots_se, falso_raw, _normalizar_frase(falso_raw))
    for ok_raw in ("em Sergipe", "casos /SE", "Em SE 2023", "UF SE 2023", "casos dengue SE 2023"):
        assert _checar_local_presente(slots_se, ok_raw, _normalizar_frase(ok_raw))
    assert _checar_local_presente({"local": "Sergipe/SE", "granularidade_local": "estado"}, "dados UF SE", "dados uf se")
    slots_rn = {"local": "Rio Grande do Norte", "uf_local": "RN", "granularidade_local": "estado"}
    for ok_rn in ("Em RN 2023", "casos dengue RN 2023"):
        assert _checar_local_presente(slots_rn, ok_rn, _normalizar_frase(ok_rn))
    slots_bm = {"local": "bairro Nova Betânia, Mossoró/RN", "granularidade_local": "bairro_municipio"}
    assert _checar_local_presente(slots_bm, "casos no bairro Nova Betânia, Mossoró/RN", "casos no bairro nova betania mossoro rn")
    slots_bm_em = {"local": "bairro Nova Betânia, em Mossoró/RN", "granularidade_local": "bairro_municipio"}
    assert _checar_local_presente(slots_bm_em, "Nova Betânia em Mossoró", "nova betania em mossoro")

    # 2.4: Meses, dd_mm, trimestres e SE em slot vs texto
    assert not _mes_presente_no_texto(3, "03/01/2023", "03 01 2023")
    assert _mes_presente_no_texto(8, "08/2023", "08 2023")
    p_dd_mm = {"formato": "dd_mm", "inicio": "2023-12-31", "fim": "2024-01-14"}
    assert not _periodo_compativel_com_slot(p_dd_mm, "de 01/12 a 14/03 de 2024", "de 01 12 a 14 03 de 2024")
    assert _periodo_compativel_com_slot(p_dd_mm, "de 31/12 a 14/01 de 2024", "de 31 12 a 14 01 de 2024")
    assert not _checar_trim_sem_slot("4o trimestre", _normalizar_frase("4 casos no 1º trimestre"))
    assert not _checar_trim_sem_slot("1o trimestre", _normalizar_frase("quarto trimestre"))
    assert not _checar_trim_sem_slot("", _normalizar_frase("1º trimestre"))
    assert not _checar_se_faixa_slot("se 05 a 08", _normalizar_frase("SE 08 a 12 em menores de 5 anos"))
    assert not _checar_se_faixa_slot("", _normalizar_frase("SE 05 a 08"))

    # 2.5: Modo explícito exige conectivo por componente dependente (e remove 'logo' isolado)
    bp_dep2 = _bp_multi([
        BlueprintComponenteV7(id="c0", decisao="executar", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={}),
        BlueprintComponenteV7(id="c1", decisao="executar", depende_de=["c0"], ordem_discurso=1, tem_anafora=True, slots={}),
        BlueprintComponenteV7(id="c2", decisao="executar", depende_de=["c1"], ordem_discurso=2, tem_anafora=True, slots={}),
    ])
    p_logo = "levante casos; apaga logo os registros; mostre a taxa"
    anot_logo = SimpleNamespace(
        entrada=SimpleNamespace(pergunta=p_logo, historico=[]),
        componentes=[
            _comp_anot("c0", "executar", "levante casos", 0, 13),
            _comp_anot("c1", "executar", "apaga logo os registros", 15, 38, depende_de=["c0"]),
            _comp_anot("c2", "executar", "mostre a taxa", 40, 53, depende_de=["c1"]),
        ],
    )
    assert _checar_modo_relacao_estrutural(bp_dep2, anot_logo, CONFIG_VALIDACAO_PILOTO) == "CONECTIVO_EXPLICITO_AUSENTE"

    p_so_c2 = "levante casos; mostre obitos; e com base nisso veja a taxa"
    anot_so_c2 = SimpleNamespace(
        entrada=SimpleNamespace(pergunta=p_so_c2, historico=[]),
        componentes=[
            _comp_anot("c0", "executar", "levante casos", 0, 13),
            _comp_anot("c1", "executar", "mostre obitos", 15, 28, depende_de=["c0"]),
            _comp_anot("c2", "executar", "veja a taxa", 47, 58, depende_de=["c1"]),
        ],
    )
    assert _checar_modo_relacao_estrutural(bp_dep2, anot_so_c2, CONFIG_VALIDACAO_PILOTO) == "CONECTIVO_EXPLICITO_AUSENTE"

    p_ok_dep2 = "levante casos; a partir disso, mostre obitos; com base nisso, veja a taxa"
    anot_ok_dep2 = SimpleNamespace(
        entrada=SimpleNamespace(pergunta=p_ok_dep2, historico=[]),
        componentes=[
            _comp_anot("c0", "executar", "levante casos", 0, 13),
            _comp_anot("c1", "executar", "mostre obitos", 31, 44, depende_de=["c0"]),
            _comp_anot("c2", "executar", "veja a taxa", 62, 73, depende_de=["c1"]),
        ],
    )
    assert _checar_modo_relacao_estrutural(bp_dep2, anot_ok_dep2, CONFIG_VALIDACAO_PILOTO) is None

    # 2.6: Isenção unilateral apenas para hiperônimo 'SRAG'
    assert _checar_substituicao_agravo_span("casos de influenza A", "COVID-19") == "AGRAVO_DIVERGENTE_BLUEPRINT"
    assert _checar_substituicao_agravo_span("casos de influenza A", "SRAG") == "AGRAVO_DIVERGENTE_BLUEPRINT"
    assert _checar_substituicao_agravo_span("casos de SRAG", "COVID-19") is None

    # Médios/Baixos: catáfora reversa generalizada, nao_respondivel ASCII/clarificar agravo, ordem_discurso fail-closed
    bp_rev = _bp_multi(
        [
            BlueprintComponenteV7(
                id="c0",
                decisao="executar",
                depende_de=[],
                ordem_discurso=1,
                tem_anafora=False,
                slots={
                    "agravo": "dengue",
                    "local": "São Luís/MA",
                    "subgrupo": "sexo feminino",
                    "periodo": "em 2023",
                    "periodo_canonico": {"formato": "ano", "inicio": "2023-01-01", "fim": "2023-12-31"},
                },
            ),
            BlueprintComponenteV7(
                id="c1",
                decisao="executar",
                depende_de=["c0"],
                ordem_discurso=0,
                tem_anafora=True,
                slots={
                    "agravo": "dengue",
                    "local": "São Luís/MA",
                    "subgrupo": "sexo feminino",
                    "periodo": "em 2023",
                    "periodo_canonico": {"formato": "ano", "inicio": "2023-01-01", "fim": "2023-12-31"},
                },
            ),
        ],
        eh_ordem_reversa=True,
    )
    anot_rev = SimpleNamespace(
        entrada=SimpleNamespace(pergunta="letalidade em mulheres em São Luís/MA em 2023 considerando dengue", historico=[]),
        componentes=[
            _comp_anot("c1", "executar", "letalidade de dengue em mulheres em São Luís/MA em 2023", 0, 52, depende_de=["c0"]),
            _comp_anot("c0", "executar", "considerando esses casos", 53, 76),
        ],
    )
    for chave_cat in ("local", "periodo", "subgrupo"):
        assert _slot_ja_introduzido_catafora_reversa(bp_rev, anot_rev.componentes[1], chave_cat, bp_rev.componentes[0].slots, anot_rev)

    assert (
        _checar_fidelidade_agravo_componente(
            bp_ref_loc_sem_hist,
            _comp_anot("c0", "nao_respondivel", "quais os casos futuros em 2028"),
            {"agravo": "dengue"},
            set(),
            SimpleNamespace(entrada=SimpleNamespace(pergunta="quais os casos futuros em 2028", historico=[])),
        )
        == "SLOT_OBRIGATORIO_AUSENTE_TEXTO"
    )
    assert (
        _checar_fidelidade_agravo_componente(
            bp_ref_loc_sem_hist,
            _comp_anot("c0", "clarificar", "quantos casos tivemos hoje"),
            {"agravo": "dengue", "slot_ausente_ou_ambiguo": "agravo"},
            set(),
            SimpleNamespace(entrada=SimpleNamespace(pergunta="quantos casos tivemos hoje", historico=[])),
        )
        is None
    )

    anot_sem_offset = SimpleNamespace(
        entrada=SimpleNamespace(pergunta="abc", historico=[]),
        componentes=[_comp_anot("c0", "executar", "abc", inicio=None, fim=None)],
    )
    assert _checar_ordem_discurso(bp_ref_loc_sem_hist, anot_sem_offset) == "ORDEM_DISCURSO_INCOERENTE"


def test_auditoria_etapa2_cache_prompt_hashes_salvamento_e_lote(tmp_path: Path) -> None:
    from dataset_analitico.corpus.planejador_blueprints import BlueprintComponenteV7, BlueprintExemploV7
    from dataset_analitico.corpus.realizador import (
        CONFIG_VALIDACAO_PILOTO,
        DEFAULT_MODEL_ID,
        _preparar_registros_salvamento,
        _reconstruir_pergunta_marcada,
        carregar_cache_realizacoes_com_diagnostico,
        processar_respostas_lote,
        salvar_cache_realizacoes_jsonl,
    )

    def _bp_simples(bid: str, *, par_minimo_id: str | None = None, dec: str = "executar") -> BlueprintExemploV7:
        slots_c0 = (
            {
                "agravo": "dengue",
                "metrica": "total absoluto de notificações",
                "periodo": "em agosto de 2023",
                "periodo_canonico": {"formato": "mes_ano", "inicio": "2023-08-01", "fim": "2023-08-31"},
                "local": "Maranhão",
                "uf_local": "MA",
                "granularidade_local": "estado",
            }
            if dec == "executar"
            else {"tema_documental": "Classificação de caso suspeito de dengue", "agravo": "dengue"}
        )
        return BlueprintExemploV7(
            blueprint_id=bid,
            papel="dev_interno",
            familia_id=f"fam_{bid}",
            raiz_id=f"raiz_{bid}",
            template_id="tpl_s",
            cenario_canonico_id=f"cen_{bid}",
            decisao_indice=dec,
            aridade=1,
            topologia="unico",
            estilo="coloquial_tecnico",
            canal="chat",
            densidade_slots="media",
            data_referencia="2024-03-23",
            tem_preambulo=False,
            tem_historico=False,
            modo_relacao=None,
            eh_ordem_reversa=False,
            par_minimo_id=par_minimo_id,
            origem_dado="sinan",
            componentes=[
                BlueprintComponenteV7(
                    id="c0",
                    decisao=dec,
                    depende_de=[],
                    ordem_discurso=0,
                    tem_anafora=False,
                    slots=slots_c0,
                ),
            ],
        )

    bp1 = _bp_simples("bp_cache_1")
    bp2 = _bp_simples("bp_cache_2")
    mapa_bps = {bp1.blueprint_id: bp1, bp2.blueprint_id: bp2}
    hash_antigo = "a" * 64
    hash_novo = "b" * 64

    resp1 = {
        "blueprint_id": bp1.blueprint_id,
        "pergunta_marcada": "[[c0|Quantos casos de dengue no Maranhão em agosto de 2023]]?",
        "historico": [],
        "evidencias_citadas": [],
        "esclarecimento": None,
    }
    resp2 = {
        "blueprint_id": bp2.blueprint_id,
        "pergunta_marcada": "[[c0|Qual o total de casos de dengue no Maranhão em agosto de 2023]]?",
        "historico": [],
        "evidencias_citadas": [],
        "esclarecimento": None,
    }

    res_ant = processar_respostas_lote(
        [resp1, resp2], mapa_blueprints=mapa_bps, config=CONFIG_VALIDACAO_PILOTO, prompt_hash=hash_antigo,
    )
    res_nov = processar_respostas_lote(
        [resp1], mapa_blueprints={bp1.blueprint_id: bp1}, config=CONFIG_VALIDACAO_PILOTO, prompt_hash=hash_novo,
    )
    assert len(res_ant["aprovados"]) == 2 and len(res_nov["aprovados"]) == 1

    cache_path = tmp_path / "cache.jsonl"
    salvar_cache_realizacoes_jsonl(cache_path, res_ant["aprovados"], prompt_hash=hash_antigo)
    salvar_cache_realizacoes_jsonl(cache_path, res_nov["aprovados"], prompt_hash=hash_novo)

    val_novo_first, diag_nf = carregar_cache_realizacoes_com_diagnostico(
        cache_path,
        mapa_blueprints=mapa_bps,
        prompt_hash=hash_novo,
        prompt_hashes_aceitos=[hash_novo, hash_antigo],
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert diag_nf["validos"] == 2 and diag_nf["prompt_divergente"] == 0
    assert val_novo_first[bp1.blueprint_id]["prompt_hash"] == hash_novo
    assert val_novo_first[bp2.blueprint_id]["prompt_hash"] == hash_antigo

    val_ant_first, _ = carregar_cache_realizacoes_com_diagnostico(
        cache_path,
        mapa_blueprints=mapa_bps,
        prompt_hash=hash_novo,
        prompt_hashes_aceitos=[hash_antigo, hash_novo],
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert val_ant_first[bp1.blueprint_id]["prompt_hash"] == hash_antigo

    val_so_novo, diag_sn = carregar_cache_realizacoes_com_diagnostico(
        cache_path,
        mapa_blueprints=mapa_bps,
        prompt_hash=hash_novo,
        config=CONFIG_VALIDACAO_PILOTO,
    )
    assert diag_sn["validos"] == 1 and diag_sn["prompt_divergente"] == 1
    assert list(val_so_novo) == [bp1.blueprint_id]

    # _preparar_registros_salvamento preenche strings vazias com defaults não vazios
    preps, ign = _preparar_registros_salvamento(
        [{"blueprint_id": "bp_x", "spec_hash": "sh", "prompt_hash": "", "model_id": ""}],
        model_id=None,
        prompt_hash=None,
    )
    assert ign == [] and len(preps) == 1
    prep_item = next(iter(preps.values()))
    assert prep_item["model_id"] == DEFAULT_MODEL_ID and prep_item["prompt_hash"]

    # _reconstruir_pergunta_marcada rejeita inicio=None e inicio=bool
    assert _reconstruir_pergunta_marcada({"entrada": {"pergunta": "teste"}, "componentes": [{"id": "c0", "trecho": {"fonte": "pergunta", "inicio": None, "fim": 5, "texto": "teste"}}]}) == ""
    assert _reconstruir_pergunta_marcada({"entrada": {"pergunta": "teste"}, "componentes": [{"id": "c0", "trecho": {"fonte": "pergunta", "inicio": True, "fim": 5, "texto": "teste"}}]}) == ""

    # processar_respostas_lote(..., ja_aprovados_pares=...) preserva item de par já aprovado no cache
    bp_par = _bp_simples("bp_par_a", par_minimo_id="pm_01")
    resp_par = {
        "blueprint_id": bp_par.blueprint_id,
        "pergunta_marcada": "[[c0|Quantos casos de dengue no Maranhão em agosto de 2023]]?",
        "historico": [],
        "evidencias_citadas": [],
        "esclarecimento": None,
    }
    res_orfao = processar_respostas_lote(
        [resp_par], mapa_blueprints={bp_par.blueprint_id: bp_par}, config=CONFIG_VALIDACAO_PILOTO,
    )
    assert res_orfao["aprovados"] == []
    res_com_par = processar_respostas_lote(
        [resp_par],
        mapa_blueprints={bp_par.blueprint_id: bp_par},
        config=CONFIG_VALIDACAO_PILOTO,
        ja_aprovados_pares={"pm_01"},
    )
    assert len(res_com_par["aprovados"]) == 1


def test_planejador_bloqueia_referente_sem_ancora_com_slot_irmao() -> None:
    from dataset_analitico.corpus.planejador_blueprints import auditar_pares_minimos, gerar_blueprints_de_plano
    from dataset_analitico.corpus.recursos import particionar_paragrafos_manuais_por_papel
    from dataset_analitico.corpus.desenho import carregar_e_validar_desenho, resolver_plano_testemunha_papel

    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    por_papel = particionar_paragrafos_manuais_por_papel()
    plano_dev = resolver_plano_testemunha_papel("dev_interno", desenho.particoes_planejadas["dev_interno"], desenho)
    bps = gerar_blueprints_de_plano(
        papel="dev_interno",
        plano_papel=plano_dev,
        ancoras_manuais=por_papel["dev_interno"],
    )
    assert auditar_pares_minimos(bps) == []
    for bp in bps:
        for comp in bp.componentes:
            mot = str(comp.slots.get("motivo_ambiguo", ""))
            if mot == "referente_local_sem_ancora":
                assert not any(oc.id != comp.id and bool(oc.slots.get("local")) for oc in bp.componentes)
            elif mot == "referente_agravo_sem_ancora":
                assert not any(oc.id != comp.id and bool(oc.slots.get("agravo")) for oc in bp.componentes)

    bp20 = next(b for b in bps if b.blueprint_id == "bp_dev_interno_00020")
    assert bp20.componentes[2].slots.get("motivo_ambiguo") == "premissa_local_conflitante"
    bp37 = next(b for b in bps if b.blueprint_id == "bp_dev_interno_00037")
    assert bp37.componentes[0].slots.get("motivo_ambiguo") == "referente_local_sem_ancora"


def test_marcadores_dependencia_diante_depois_e_bairros_genericos_sem_prefixo() -> None:
    from types import SimpleNamespace

    from dataset_analitico.corpus.planejador_blueprints import BlueprintComponenteV7, BlueprintExemploV7
    from dataset_analitico.corpus.realizador import (
        CONFIG_VALIDACAO_PILOTO,
        _checar_modo_relacao_estrutural,
        calcular_prompt_hash_instrucoes,
    )
    from dataset_analitico.corpus.recursos import detectar_vazamento_local_texto

    bp_dep = BlueprintExemploV7(
        blueprint_id="bp_test_marcadores_diante_depois",
        papel="dev_interno",
        familia_id="fam_md",
        raiz_id="raiz_md",
        template_id="tpl_md",
        cenario_canonico_id="cen_md",
        decisao_indice="executar",
        aridade=2,
        topologia="linear",
        estilo="coloquial_tecnico",
        canal="chat",
        densidade_slots="media",
        data_referencia="2024-03-23",
        tem_preambulo=False,
        tem_historico=False,
        modo_relacao="explicita",
        eh_ordem_reversa=False,
        par_minimo_id=None,
        origem_dado="sinan",
        componentes=[
            BlueprintComponenteV7(id="c0", decisao="executar", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={}),
            BlueprintComponenteV7(id="c1", decisao="executar", depende_de=["c0"], ordem_discurso=1, tem_anafora=True, slots={}),
        ],
    )

    def _comp(cid: str, texto: str, ini: int, fim: int, dep: list[str] | None = None) -> Any:
        return SimpleNamespace(
            id=cid,
            decisao="executar",
            depende_de=list(dep or []),
            trecho=SimpleNamespace(fonte="pergunta", inicio=ini, fim=fim, texto=texto),
        )

    c0_txt = "total de notificações de dengue em 2023"
    for c1_txt in (
        "diante desse caso, levantar os óbitos",
        "depois disso, comparar com o trimestre anterior",
    ):
        perg = f"{c0_txt}; {c1_txt}?"
        ini_c1 = perg.index(c1_txt)
        anot = SimpleNamespace(
            entrada=SimpleNamespace(pergunta=perg, historico=[]),
            componentes=[
                _comp("c0", c0_txt, 0, len(c0_txt)),
                _comp("c1", c1_txt, ini_c1, ini_c1 + len(c1_txt), dep=["c0"]),
            ],
        )
        assert _checar_modo_relacao_estrutural(bp_dep, anot, CONFIG_VALIDACAO_PILOTO) is None

    assert detectar_vazamento_local_texto("casos de dengue no Brasil em 2023", "dev_interno") is None
    assert detectar_vazamento_local_texto("notificações no Hospital de referência", "dev_interno") is None
    assert detectar_vazamento_local_texto("casos de dengue no bairro Brasil", "dev_interno") == "bairro brasil"
    assert calcular_prompt_hash_instrucoes() == "d2609dd1fca233af84fe16d60701d043ce7cff54b34be6e7d860861c90ad24d5"


def test_planejador_promove_modo_implicita_ambiguo_para_explicita() -> None:
    from dataset_analitico.corpus.planejador_blueprints import auditar_pares_minimos, gerar_blueprints_de_plano
    from dataset_analitico.corpus.recursos import particionar_paragrafos_manuais_por_papel
    from dataset_analitico.corpus.desenho import carregar_e_validar_desenho, resolver_plano_testemunha_papel

    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    por_papel = particionar_paragrafos_manuais_por_papel()
    plano_dev = resolver_plano_testemunha_papel("dev_interno", desenho.particoes_planejadas["dev_interno"], desenho)
    bps = gerar_blueprints_de_plano(
        papel="dev_interno",
        plano_papel=plano_dev,
        ancoras_manuais=por_papel["dev_interno"],
    )
    assert len(bps) == 150
    assert auditar_pares_minimos(bps) == []

    for bp in bps:
        if bp.modo_relacao == "implicita" and any(c.depende_de for c in bp.componentes):
            assert not (bp.aridade >= 3 and bp.topologia in {"linear", "divergente"}), bp.blueprint_id
            assert bp.estilo != "indireto_eliptico_historico", bp.blueprint_id

    por_id = {bp.blueprint_id: bp for bp in bps}
    for bid in (
        "bp_dev_interno_00072",
        "bp_dev_interno_00082",
        "bp_dev_interno_00085",
        "bp_dev_interno_00109",
        "bp_dev_interno_00116",
        "bp_dev_interno_00123",
        "bp_dev_interno_00125",
    ):
        assert por_id[bid].modo_relacao == "explicita", bid

    assert any(
        bp.modo_relacao == "implicita" and any(c.depende_de for c in bp.componentes)
        for bp in bps
    )


def test_marcadores_dependencia_retrospectivos_voltando_retomando() -> None:
    """Marcadores retrospectivos em retomada de ramo não devem quebrar o prompt_hash nem falhar em modo explicita."""
    from types import SimpleNamespace

    from dataset_analitico.corpus.planejador_blueprints import BlueprintComponenteV7, BlueprintExemploV7
    from dataset_analitico.corpus.realizador import (
        CONFIG_VALIDACAO_PILOTO,
        _checar_modo_relacao_estrutural,
    )

    assert (
        calcular_prompt_hash_instrucoes()
        == "d2609dd1fca233af84fe16d60701d043ce7cff54b34be6e7d860861c90ad24d5"
    )

    c0_txt = "quantos casos confirmados de COVID-19 ocorreram no Maranhão"
    for frase in (
        "voltando à COVID-19 inicial, quais foram os óbitos notificados",
        "voltando ao tema da rubéola, qual a taxa de incidência",
        "retomando esse agravo, informe o total de hospitalizações",
    ):
        pergunta = f"{c0_txt}; {frase}?"
        ini0 = 0
        fim0 = len(c0_txt)
        ini1 = pergunta.index(frase)
        fim1 = ini1 + len(frase)
        bp = BlueprintExemploV7(
            blueprint_id="bp_test_voltando_retomando",
            papel="dev_interno",
            familia_id="fam_teste",
            raiz_id="raiz_teste",
            template_id="tpl_teste",
            cenario_canonico_id="cen_teste",
            decisao_indice="mista",
            aridade=2,
            topologia="linear",
            estilo="formal_institucional",
            canal="email_cievs",
            densidade_slots="cheio",
            data_referencia="2024-06-15",
            tem_preambulo=False,
            tem_historico=False,
            modo_relacao="explicita",
            eh_ordem_reversa=False,
            par_minimo_id=None,
            origem_dado="sintetico",
            componentes=[
                BlueprintComponenteV7(
                    id="c0",
                    decisao="executar",
                    depende_de=[],
                    ordem_discurso=0,
                    tem_anafora=False,
                    slots={"agravo": "COVID-19"},
                ),
                BlueprintComponenteV7(
                    id="c1",
                    decisao="executar",
                    depende_de=["c0"],
                    ordem_discurso=1,
                    tem_anafora=True,
                    slots={"agravo": "COVID-19"},
                ),
            ],
        )
        anotacao = SimpleNamespace(
            entrada=SimpleNamespace(pergunta=pergunta, historico=[]),
            componentes=[
                SimpleNamespace(
                    id="c0",
                    trecho=SimpleNamespace(fonte="pergunta", inicio=ini0, fim=fim0, texto=c0_txt),
                ),
                SimpleNamespace(
                    id="c1",
                    trecho=SimpleNamespace(fonte="pergunta", inicio=ini1, fim=fim1, texto=frase),
                ),
            ],
        )
        assert _checar_modo_relacao_estrutural(bp, anotacao, CONFIG_VALIDACAO_PILOTO) is None, frase


def test_validacao_ms_se_coordenacao_none_reversa_clarificar_e_cache_defensivo(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from dataset_analitico.corpus.planejador_blueprints import BlueprintComponenteV7, BlueprintExemploV7
    from dataset_analitico.corpus.realizador import (
        CONFIG_VALIDACAO_PILOTO,
        _checar_clarificar_ausencia,
        _checar_modo_relacao_estrutural,
        _checar_se_faixa_slot,
        _checar_slots_pos_llm,
        _normalizar_frase,
        _reconstruir_pergunta_marcada,
        calcular_prompt_hash_instrucoes,
        carregar_cache_realizacoes_com_diagnostico,
    )
    from dataset_analitico.corpus.realizador.validacao import _uf_presente_raw

    # 1.1: intervalo None em componentes sem inicio/fim não levanta TypeError
    bp_indep = BlueprintExemploV7(
        blueprint_id="bp_indep_none",
        papel="dev_interno",
        familia_id="f_ind",
        raiz_id="r_ind",
        template_id="tpl_ind",
        cenario_canonico_id="cen_ind",
        decisao_indice="executar",
        aridade=2,
        topologia="independente",
        estilo="formal_gestor",
        canal="chat",
        densidade_slots="media",
        data_referencia="2024-03-01",
        tem_preambulo=False,
        tem_historico=False,
        modo_relacao="explicita",
        eh_ordem_reversa=False,
        par_minimo_id=None,
        origem_dado="sintetico",
        componentes=[
            BlueprintComponenteV7(id="c0", decisao="executar", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={}),
            BlueprintComponenteV7(id="c1", decisao="executar", depende_de=[], ordem_discurso=1, tem_anafora=False, slots={}),
        ],
    )
    anot_sem_ini = SimpleNamespace(
        entrada=SimpleNamespace(pergunta="quantos casos em 2024? qual a taxa em 2023?", historico=[]),
        componentes=[
            SimpleNamespace(id="c0", trecho=SimpleNamespace(fonte="pergunta", inicio=None, fim=None, texto="quantos casos")),
            SimpleNamespace(id="c1", trecho=SimpleNamespace(fonte="pergunta", inicio=25, fim=40, texto="qual a taxa")),
        ],
    )
    assert _checar_modo_relacao_estrutural(bp_indep, anot_sem_ini, CONFIG_VALIDACAO_PILOTO) == "CONECTIVO_EXPLICITO_AUSENTE"

    # 1.2: Colisão MS (Ministério da Saúde vs Mato Grosso do Sul) e SE:
    bp_clar_1 = BlueprintExemploV7(
        blueprint_id="bp_clar_1",
        papel="dev_interno",
        familia_id="f_cl",
        raiz_id="r_cl",
        template_id="tpl_cl",
        cenario_canonico_id="cen_cl",
        decisao_indice="clarificar",
        aridade=1,
        topologia="unico",
        estilo="formal_gestor",
        canal="chat",
        densidade_slots="media",
        data_referencia="2024-03-01",
        tem_preambulo=False,
        tem_historico=False,
        modo_relacao=None,
        eh_ordem_reversa=False,
        par_minimo_id=None,
        origem_dado="sintetico",
        componentes=[
            BlueprintComponenteV7(id="c0", decisao="clarificar", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={}),
        ],
    )
    comp_clar = SimpleNamespace(id="c0", decisao="clarificar", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=20, texto="dados"))
    for ok_ms in (
        "segundo o manual do MS em 2024?",
        "conforme boletim do MS?",
        "dados do MS sobre arboviroses?",
        "orientação do Ministério da Saúde (MS)?",
    ):
        err_ok = _checar_clarificar_ausencia(
            bp_clar_1, comp_clar, {"slot_ausente_ou_ambiguo": "local"}, CONFIG_VALIDACAO_PILOTO,
            SimpleNamespace(entrada=SimpleNamespace(pergunta=ok_ms, historico=[])),
        )
        assert err_ok is None, ok_ms
    for leak_uf in ("casos de dengue no MS?", "quais os dados de dengue no MS?", "casos de dengue em SP?"):
        err_leak = _checar_clarificar_ausencia(
            bp_clar_1, comp_clar, {"slot_ausente_ou_ambiguo": "local"}, CONFIG_VALIDACAO_PILOTO,
            SimpleNamespace(entrada=SimpleNamespace(pergunta=leak_uf, historico=[])),
        )
        assert err_leak == "SLOT_AUSENTE_PREENCHIDO_CLARIFICAR", leak_uf

    assert _uf_presente_raw("MS", "qual a incidência no MS em 2023") is True
    assert _uf_presente_raw("MS", "dengue MS 2023") is True
    assert _uf_presente_raw("MS", "segundo o MS as diretrizes") is False
    assert _uf_presente_raw("MS", "manual do MS") is False
    assert _uf_presente_raw("SE", "na SE: 05 de 2024") is False

    # 1.3: _RE_SE_NUMEROS com hífen/travessão, SEs e 'até a'
    for ok_se in ("SE 05-08 de 2024", "SE 05–08 de 2024", "SEs 05 a 08 de 2024", "da SE 05 até a 08 de 2024"):
        assert _checar_se_faixa_slot("se 05 a 08", _normalizar_frase(ok_se)) is True, ok_se
    assert _checar_se_faixa_slot("se 05 a 08", _normalizar_frase("SE 05 em 2023")) is False

    # 1.4 & 1.5: clarificar ordem reversa catafórica e localidade_ambigua
    bp_rev_clar = BlueprintExemploV7(
        blueprint_id="bp_rev_clar",
        papel="dev_interno",
        familia_id="f_rc",
        raiz_id="r_rc",
        template_id="tpl_rc",
        cenario_canonico_id="cen_rc",
        decisao_indice="clarificar",
        aridade=2,
        topologia="linear",
        estilo="formal_gestor",
        canal="chat",
        densidade_slots="media",
        data_referencia="2024-03-01",
        tem_preambulo=False,
        tem_historico=False,
        modo_relacao="explicita",
        eh_ordem_reversa=True,
        par_minimo_id=None,
        origem_dado="sintetico",
        componentes=[
            BlueprintComponenteV7(
                id="c0", decisao="clarificar", depende_de=[], ordem_discurso=1, tem_anafora=False,
                slots={
                    "tipo_ambiguidade": "lexical",
                    "motivo_ambiguo": "localidade_ambigua",
                    "slot_ausente_ou_ambiguo": "local",
                    "agravo": "dengue",
                    "periodo_canonico": {"formato": "mes_isolado", "inicio": "2024-02-01", "fim": "2024-02-29", "texto": "fevereiro de 2024"},
                },
            ),
            BlueprintComponenteV7(
                id="c1", decisao="executar", depende_de=["c0"], ordem_discurso=0, tem_anafora=True,
                slots={
                    "agravo": "dengue",
                    "metrica": "total absoluto de notificações",
                    "periodo_canonico": {"formato": "mes_isolado", "inicio": "2024-02-01", "fim": "2024-02-29", "texto": "fevereiro de 2024"},
                },
            ),
        ],
    )
    anot_rev_ok = SimpleNamespace(
        entrada=SimpleNamespace(pergunta="em fevereiro de 2024 informe notificações de dengue e como anda a dengue por aqui?", historico=[]),
        componentes=[
            SimpleNamespace(id="c1", decisao="executar", depende_de=["c0"], trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=55, texto="em fevereiro de 2024 informe notificações de dengue")),
            SimpleNamespace(id="c0", decisao="clarificar", depende_de=[], trecho=SimpleNamespace(fonte="pergunta", inicio=58, fim=85, texto="como anda a dengue por aqui")),
        ],
    )
    assert _checar_slots_pos_llm(bp_rev_clar, anot_rev_ok, CONFIG_VALIDACAO_PILOTO) is None

    anot_loc_amb_vaz = SimpleNamespace(
        entrada=SimpleNamespace(pergunta="em fevereiro de 2024 informe notificações de dengue e como anda a dengue em São Luís?", historico=[]),
        componentes=[
            SimpleNamespace(id="c1", decisao="executar", depende_de=["c0"], trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=55, texto="em fevereiro de 2024 informe notificações de dengue")),
            SimpleNamespace(id="c0", decisao="clarificar", depende_de=[], trecho=SimpleNamespace(fonte="pergunta", inicio=58, fim=89, texto="como anda a dengue em São Luís")),
        ],
    )
    assert _checar_slots_pos_llm(bp_rev_clar, anot_loc_amb_vaz, CONFIG_VALIDACAO_PILOTO) == "SLOT_AUSENTE_PREENCHIDO_CLARIFICAR"

    # cache.py: anotação parcial não levanta AttributeError/KeyError e diagnóstico modelo_divergente é determinístico
    assert _reconstruir_pergunta_marcada({"entrada": None, "componentes": None}) == ""
    assert _reconstruir_pergunta_marcada({"entrada": {"pergunta": "abc"}, "componentes": [{"trecho": {"fonte": "pergunta"}}]}) == ""

    p_hash = calcular_prompt_hash_instrucoes()
    bp_cache = BlueprintExemploV7(
        blueprint_id="bp_c0", papel="dev_interno", familia_id="fc", raiz_id="rc",
        template_id="tc", cenario_canonico_id="cc", decisao_indice="fora_escopo",
        aridade=1, topologia="unico", estilo="formal_gestor", canal="chat",
        densidade_slots="minima", data_referencia="2024-01-01", tem_preambulo=False,
        tem_historico=False, modo_relacao=None, eh_ordem_reversa=False,
        par_minimo_id=None, origem_dado="sintetico",
        componentes=[BlueprintComponenteV7(id="c0", decisao="fora_escopo", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={"motivo_fora_escopo": "suporte_ti_acesso"})],
    )
    reg_bom = {
        "blueprint_id": "bp_c0",
        "spec_hash": bp_cache.spec_hash(),
        "prompt_hash": p_hash,
        "model_id": "m-certo",
        "anotacao": {"entrada": {"pergunta": "Quero resetar minha senha de acesso?", "historico": []}, "componentes": [{"id": "c0", "trecho": {"fonte": "pergunta", "inicio": 0, "fim": 35, "texto": "Quero resetar minha senha de acesso"}}]},
    }
    reg_outro = {**reg_bom, "model_id": "m-outro"}
    reg_mal = {"blueprint_id": "bp_c0", "spec_hash": bp_cache.spec_hash(), "prompt_hash": p_hash, "model_id": "m-certo", "anotacao": {"entrada": None, "componentes": None}}
    c1 = tmp_path / "c1.jsonl"
    c2 = tmp_path / "c2.jsonl"
    c1.write_text("\n".join(json.dumps(r) for r in (reg_bom, reg_outro)) + "\n", encoding="utf-8")
    c2.write_text("\n".join(json.dumps(r) for r in (reg_outro, reg_bom)) + "\n", encoding="utf-8")
    _, d1 = carregar_cache_realizacoes_com_diagnostico(c1, mapa_blueprints={"bp_c0": bp_cache}, model_id="m-certo")
    _, d2 = carregar_cache_realizacoes_com_diagnostico(c2, mapa_blueprints={"bp_c0": bp_cache}, model_id="m-certo")
    assert d1["modelo_divergente"] == 0
    assert d2["modelo_divergente"] == 0
    assert d1["validos"] == 1 and d2["validos"] == 1

    c3 = tmp_path / "c3.jsonl"
    c3.write_text(json.dumps(reg_outro) + "\n", encoding="utf-8")
    _, d3 = carregar_cache_realizacoes_com_diagnostico(c3, mapa_blueprints={"bp_c0": bp_cache}, model_id="m-certo")
    assert d3["modelo_divergente"] == 1
    assert d3["validos"] == 0

    c_mal = tmp_path / "cmal.jsonl"
    c_mal.write_text(json.dumps(reg_mal) + "\n", encoding="utf-8")
    val_mal, diag_mal = carregar_cache_realizacoes_com_diagnostico(c_mal, mapa_blueprints={"bp_c0": bp_cache}, model_id="m-certo")
    assert val_mal == {}
    assert sum(diag_mal["revalidacao_falhou"].values()) == 1


def test_marcadores_ademais_coordenacao_e_retomada_sobre_mesmo_inicial() -> None:
    """Conectivos legítimos (`Ademais`, `sobre o mesmo agravo`, `sobre a demanda inicial`, `em relação ao mesmo cenário`) devem passar."""
    from types import SimpleNamespace

    from dataset_analitico.corpus.planejador_blueprints import BlueprintComponenteV7, BlueprintExemploV7
    from dataset_analitico.corpus.realizador import (
        CONFIG_VALIDACAO_PILOTO,
        _checar_modo_relacao_estrutural,
    )

    c0 = "Qual o risco de transmissão fetal da rubéola na gravidez"
    for frase_dep in (
        "Sobre o mesmo agravo, quanto foi gasto do bolso em farmácia privada",
        "Também sobre a investigação inicial, mostre a série semanal",
        "Ainda em relação ao mesmo cenário, quantos casos graves ocorreram",
    ):
        pergunta = f"{c0}? {frase_dep}?"
        ini1 = pergunta.index(frase_dep)
        bp_dep = BlueprintExemploV7(
            blueprint_id="bp_test_retomada_mesmo",
            papel="reserva_confirmatoria",
            familia_id="fam_teste",
            raiz_id="raiz_teste",
            template_id="tpl_teste",
            cenario_canonico_id="cen_teste",
            decisao_indice="mista",
            aridade=2,
            topologia="estrela",
            estilo="formal_institucional",
            canal="chat",
            densidade_slots="media",
            data_referencia="2025-05-01",
            tem_preambulo=False,
            tem_historico=False,
            modo_relacao="explicita",
            eh_ordem_reversa=False,
            par_minimo_id=None,
            origem_dado="sintetico",
            componentes=[
                BlueprintComponenteV7(id="c0", decisao="documental", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={"agravo": "rubéola"}),
                BlueprintComponenteV7(id="c1", decisao="executar", depende_de=["c0"], ordem_discurso=1, tem_anafora=True, slots={"agravo": "rubéola"}),
            ],
        )
        anot_dep = SimpleNamespace(
            entrada=SimpleNamespace(pergunta=pergunta, historico=[]),
            componentes=[
                SimpleNamespace(id="c0", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=len(c0), texto=c0)),
                SimpleNamespace(id="c1", trecho=SimpleNamespace(fonte="pergunta", inicio=ini1, fim=ini1 + len(frase_dep), texto=frase_dep)),
            ],
        )
        assert _checar_modo_relacao_estrutural(bp_dep, anot_dep, CONFIG_VALIDACAO_PILOTO) is None, frase_dep

    frase_coord = "Ademais, apure o trajeto horário por GPS"
    pergunta_coord = f"{c0}? {frase_coord}."
    ini_coord = pergunta_coord.index(frase_coord)
    bp_coord = BlueprintExemploV7(
        blueprint_id="bp_test_ademais_coord",
        papel="reserva_confirmatoria",
        familia_id="fam_teste",
        raiz_id="raiz_teste",
        template_id="tpl_teste",
        cenario_canonico_id="cen_teste",
        decisao_indice="mista",
        aridade=2,
        topologia="paralelo",
        estilo="formal_institucional",
        canal="chat",
        densidade_slots="media",
        data_referencia="2025-05-01",
        tem_preambulo=False,
        tem_historico=False,
        modo_relacao="explicita",
        eh_ordem_reversa=False,
        par_minimo_id=None,
        origem_dado="sintetico",
        componentes=[
            BlueprintComponenteV7(id="c0", decisao="documental", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={"agravo": "rubéola"}),
            BlueprintComponenteV7(id="c1", decisao="fora_escopo", depende_de=[], ordem_discurso=1, tem_anafora=False, slots={"motivo_fora_escopo": "rastreamento_gps"}),
        ],
    )
    anot_coord = SimpleNamespace(
        entrada=SimpleNamespace(pergunta=pergunta_coord, historico=[]),
        componentes=[
            SimpleNamespace(id="c0", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=len(c0), texto=c0)),
            SimpleNamespace(id="c1", trecho=SimpleNamespace(fonte="pergunta", inicio=ini_coord, fim=ini_coord + len(frase_coord), texto=frase_coord)),
        ],
    )
    assert _checar_modo_relacao_estrutural(bp_coord, anot_coord, CONFIG_VALIDACAO_PILOTO) is None


def test_regressoes_localidades_saude_bairro_trim_e_voltando_aquela() -> None:
    """Cobre `Guia de Vigilância em Saúde`, `bairro Primavera` permitido, `2º trim 2025` e `voltando àquela`/`para esse agravo`."""
    from datetime import date
    from types import SimpleNamespace

    from dataset_analitico.corpus.planejador_blueprints import BlueprintComponenteV7, BlueprintExemploV7
    from dataset_analitico.corpus.realizador import CONFIG_VALIDACAO_PILOTO, _checar_clarificar_ausencia, _checar_modo_relacao_estrutural
    from dataset_analitico.corpus.realizador.validacao import _checar_trim_sem_slot, _periodo_explicito
    from dataset_analitico.corpus.recursos.localidades import detectar_vazamento_local_texto
    from dataset_analitico.corpus.tempo_canonico import inferir_inicio_periodo_texto, validar_datas_texto_envelope

    assert detectar_vazamento_local_texto("Segundo o Guia de Vigilância em Saúde 2024.", "reserva_confirmatoria") is None
    assert detectar_vazamento_local_texto("Casos notificados em Saúde.", "reserva_confirmatoria") == "saude"
    assert (
        detectar_vazamento_local_texto(
            "Total no bairro Primavera nesse município em maio de 2025.",
            "reserva_confirmatoria",
            locais_permitidos=["bairro Primavera, em Rondolândia"],
        )
        is None
    )
    assert validar_datas_texto_envelope("Casos em SE no 2º trim 2025.", "reserva_confirmatoria") is None
    assert validar_datas_texto_envelope("Casos no 2º sem 2022.", "treino") is None
    assert inferir_inicio_periodo_texto("1º sem 2025") == date(2025, 1, 1)

    c0 = "Emita parecer de atraso em dengue"
    for ponte_e_c1, esperado in (
        ("para esse agravo, onde fica o protocolo", None),
        ("e, voltando àquela mesma doença, levante os óbitos", None),
        ("sobre o levantamento inicial, quanto variou", None),
        ("sobre aquela mesma demanda, gere o parecer", None),
        ("e, por fim, mostre os óbitos", None),
        ("depois, levante as notificações", None),
        ("e, quanto a ela, detalha o protocolo", None),
        ("reunindo esses pontos, calcule a taxa", None),
        ("seguindo essa linha, apure os óbitos", None),
        ("em complemento a essa demanda, liste o critério", None),
        ("aproveitando esse agravo, verifique os casos", None),
        ("em relação à demanda inicial de dengue, apure os casos", None),
        ("mantendo o foco nessa patologia, levante os óbitos", None),
        ("ainda referente ao agravo inicial, emita parecer", None),
        ("com foco na doença citada inicialmente, calcule a taxa", None),
        ("aproveitando o atendimento, liste outro tema", "CONECTIVO_EXPLICITO_AUSENTE"),
    ):
        c1_txt = ponte_e_c1.rsplit(", ", 1)[1]
        perg = f"{c0}; {ponte_e_c1}?"
        ini1 = perg.index(c1_txt)
        bp = BlueprintExemploV7(
            blueprint_id="bp_test_regressoes_corr",
            papel="reserva_confirmatoria",
            familia_id="fam_teste",
            raiz_id="raiz_teste",
            template_id="tpl_teste",
            cenario_canonico_id="cen_teste",
            decisao_indice="mista",
            aridade=2,
            topologia="estrela",
            estilo="formal_institucional",
            canal="chat",
            densidade_slots="media",
            data_referencia="2025-05-01",
            tem_preambulo=False,
            tem_historico=False,
            modo_relacao="explicita",
            eh_ordem_reversa=False,
            par_minimo_id=None,
            origem_dado="sintetico",
            componentes=[
                BlueprintComponenteV7(id="c0", decisao="fora_escopo", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={"motivo_fora_escopo": "pericia_juridica_responsabilidade"}),
                BlueprintComponenteV7(id="c1", decisao="executar", depende_de=["c0"], ordem_discurso=1, tem_anafora=True, slots={"agravo": "dengue"}),
            ],
        )
        anot = SimpleNamespace(
            entrada=SimpleNamespace(pergunta=perg, historico=[]),
            componentes=[
                SimpleNamespace(id="c0", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=len(c0), texto=c0)),
                SimpleNamespace(id="c1", trecho=SimpleNamespace(fonte="pergunta", inicio=ini1, fim=ini1 + len(c1_txt), texto=c1_txt)),
            ],
        )
        assert _checar_modo_relacao_estrutural(bp, anot, CONFIG_VALIDACAO_PILOTO) == esperado, ponte_e_c1

    # Subgrupo "gestantes no 2º trimestre" não deve disparar falso positivo de período explícito
    bp_gest = BlueprintExemploV7(
        blueprint_id="bp_test_gest_clar",
        papel="reserva_confirmatoria",
        familia_id="fam_teste",
        raiz_id="raiz_teste",
        template_id="tpl_teste",
        cenario_canonico_id="cen_teste",
        decisao_indice="clarificar",
        aridade=1,
        topologia="unico",
        estilo="formal_institucional",
        canal="chat",
        densidade_slots="completa",
        data_referencia="2025-05-01",
        tem_preambulo=False,
        tem_historico=False,
        modo_relacao=None,
        eh_ordem_reversa=False,
        par_minimo_id=None,
        origem_dado="sintetico",
        componentes=[
            BlueprintComponenteV7(
                id="c0",
                decisao="clarificar",
                depende_de=[],
                ordem_discurso=0,
                tem_anafora=False,
                slots={"agravo": "influenza A", "subgrupo": "gestantes no 2º trimestre", "slot_ausente_ou_ambiguo": "periodo"},
            ),
        ],
    )
    t_gest = "série semanal de influenza A em gestantes no 2º trimestre"
    anot_gest = SimpleNamespace(
        entrada=SimpleNamespace(pergunta=t_gest, historico=[]),
        componentes=[SimpleNamespace(id="c0", decisao="clarificar", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=len(t_gest), texto=t_gest))],
    )
    assert _checar_clarificar_ausencia(bp_gest, anot_gest.componentes[0], bp_gest.componentes[0].slots, CONFIG_VALIDACAO_PILOTO, anot_gest) is None

    # Simetria trim/sem em _checar_trim_sem_slot e _RE_PERIODO_EXPLICITO_CLAR sem colidir com "sem" preposição
    assert _checar_trim_sem_slot("2o trimestre de 2025", "casos no 2o trim 2025")
    assert _checar_trim_sem_slot("1o semestre de 2025", "casos no 1o sem 2025")
    assert not _checar_trim_sem_slot("1o semestre de 2025", "casos sem periodo em 2025")
    assert _periodo_explicito("casos no 2º trim", "casos no 2o trim")
    assert _periodo_explicito("casos no 1º sem", "casos no 1o sem")
    assert not _periodo_explicito("casos sem definição", "casos sem definicao")

    # SVSA/MS institucional não vaza UF MS, enquanto SES/MS continua bloqueado
    assert detectar_vazamento_local_texto("avaliação conjunta com SES e SVSA/MS", "reserva_confirmatoria") is None
    assert detectar_vazamento_local_texto("dados da SES/MS sobre febre amarela", "reserva_confirmatoria") == "MS"

    # Em multi-componente com histórico de outro componente, clarificar sem local próprio não herda local alheio do histórico
    bp_multi_clar_hist = BlueprintExemploV7(
        blueprint_id="bp_test_multi_clar_hist",
        papel="reserva_confirmatoria",
        familia_id="fam_teste_mch",
        raiz_id="raiz_teste_mch",
        template_id="tpl_teste_mch",
        cenario_canonico_id="cen_teste_mch",
        decisao_indice="executar",
        aridade=2,
        topologia="independente",
        estilo="indireto_eliptico_historico",
        canal="chat",
        densidade_slots="eliptica_historico",
        data_referencia="2025-09-20",
        tem_preambulo=False,
        tem_historico=True,
        modo_relacao="explicita",
        eh_ordem_reversa=False,
        par_minimo_id=None,
        origem_dado="sintetico",
        componentes=[
            BlueprintComponenteV7(id="c0", decisao="executar", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={"agravo": "malária", "local": "Tocantins", "uf_local": "TO", "granularidade_local": "estado"}),
            BlueprintComponenteV7(id="c1", decisao="clarificar", depende_de=[], ordem_discurso=1, tem_anafora=False, slots={"agravo": "malária", "slot_ausente_ou_ambiguo": "local", "motivo_ambiguo": "localidade_ambigua"}),
        ],
    )
    t_c0 = "Qual a distribuição de malária nessa localidade?"
    t_c1 = "E quantos óbitos de malária tivemos por aqui?"
    anot_mch_ok = SimpleNamespace(
        entrada=SimpleNamespace(pergunta=f"{t_c0} {t_c1}", historico=["Acompanhando dados de malária no Tocantins."]),
        componentes=[
            SimpleNamespace(id="c0", decisao="executar", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=len(t_c0), texto=t_c0)),
            SimpleNamespace(id="c1", decisao="clarificar", trecho=SimpleNamespace(fonte="pergunta", inicio=len(t_c0) + 1, fim=len(t_c0) + 1 + len(t_c1), texto=t_c1)),
        ],
    )
    assert _checar_clarificar_ausencia(bp_multi_clar_hist, anot_mch_ok.componentes[1], bp_multi_clar_hist.componentes[1].slots, CONFIG_VALIDACAO_PILOTO, anot_mch_ok) is None
    t_c1_vaza = "E quantos óbitos de malária tivemos em Palmas?"
    anot_mch_vaza = SimpleNamespace(
        entrada=SimpleNamespace(pergunta=f"{t_c0} {t_c1_vaza}", historico=["Acompanhando dados de malária no Tocantins."]),
        componentes=[
            SimpleNamespace(id="c0", decisao="executar", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=len(t_c0), texto=t_c0)),
            SimpleNamespace(id="c1", decisao="clarificar", trecho=SimpleNamespace(fonte="pergunta", inicio=len(t_c0) + 1, fim=len(t_c0) + 1 + len(t_c1_vaza), texto=t_c1_vaza)),
        ],
    )
    assert _checar_clarificar_ausencia(bp_multi_clar_hist, anot_mch_vaza.componentes[1], bp_multi_clar_hist.componentes[1].slots, CONFIG_VALIDACAO_PILOTO, anot_mch_vaza) == "SLOT_AUSENTE_PREENCHIDO_CLARIFICAR"

    # Brecha fechada: referente_*_sem_ancora e dependente (ancestral) NUNCA desligam a checagem do histórico
    bp_ref_hist = BlueprintExemploV7(
        blueprint_id="bp_test_ref_hist",
        papel="reserva_confirmatoria",
        familia_id="fam_teste_rh",
        raiz_id="raiz_teste_rh",
        template_id="tpl_teste_rh",
        cenario_canonico_id="cen_teste_rh",
        decisao_indice="executar",
        aridade=2,
        topologia="independente",
        estilo="indireto_eliptico_historico",
        canal="chat",
        densidade_slots="eliptica_historico",
        data_referencia="2025-09-20",
        tem_preambulo=False,
        tem_historico=True,
        modo_relacao="explicita",
        eh_ordem_reversa=False,
        par_minimo_id=None,
        origem_dado="sintetico",
        componentes=[
            BlueprintComponenteV7(id="c0", decisao="executar", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={"agravo": "dengue", "local": "Cuiabá", "uf_local": "MT", "granularidade_local": "municipio"}),
            BlueprintComponenteV7(id="c1", decisao="clarificar", depende_de=[], ordem_discurso=1, tem_anafora=False, slots={"agravo": "dengue", "slot_ausente_ou_ambiguo": "local", "motivo_ambiguo": "referente_local_sem_ancora"}),
        ],
    )
    anot_ref_leak = SimpleNamespace(
        entrada=SimpleNamespace(pergunta="Quantos casos em Cuiabá? E como está a dengue nessa localidade?", historico=["Acompanhava dados em Cuiabá desta semana..."]),
        componentes=[
            SimpleNamespace(id="c0", decisao="executar", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=24, texto="Quantos casos em Cuiabá?")),
            SimpleNamespace(id="c1", decisao="clarificar", trecho=SimpleNamespace(fonte="pergunta", inicio=25, fim=62, texto="E como está a dengue nessa localidade?")),
        ],
    )
    assert _checar_clarificar_ausencia(bp_ref_hist, anot_ref_leak.componentes[1], bp_ref_hist.componentes[1].slots, CONFIG_VALIDACAO_PILOTO, anot_ref_leak) == "SLOT_AUSENTE_PREENCHIDO_CLARIFICAR"

    bp_dep_hist = BlueprintExemploV7(
        blueprint_id="bp_test_dep_hist",
        papel="reserva_confirmatoria",
        familia_id="fam_teste_dh",
        raiz_id="raiz_teste_dh",
        template_id="tpl_teste_dh",
        cenario_canonico_id="cen_teste_dh",
        decisao_indice="executar",
        aridade=2,
        topologia="linear",
        estilo="indireto_eliptico_historico",
        canal="chat",
        densidade_slots="eliptica_historico",
        data_referencia="2025-09-20",
        tem_preambulo=False,
        tem_historico=True,
        modo_relacao="explicita",
        eh_ordem_reversa=False,
        par_minimo_id=None,
        origem_dado="sintetico",
        componentes=[
            BlueprintComponenteV7(id="c0", decisao="executar", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={"agravo": "dengue", "local": "Cuiabá", "uf_local": "MT", "granularidade_local": "municipio"}),
            BlueprintComponenteV7(id="c1", decisao="clarificar", depende_de=["c0"], ordem_discurso=1, tem_anafora=True, slots={"agravo": "dengue", "slot_ausente_ou_ambiguo": "local", "motivo_ambiguo": "localidade_ambigua"}),
        ],
    )
    assert _checar_clarificar_ausencia(bp_dep_hist, anot_ref_leak.componentes[1], bp_dep_hist.componentes[1].slots, CONFIG_VALIDACAO_PILOTO, anot_ref_leak) == "SLOT_AUSENTE_PREENCHIDO_CLARIFICAR"

    # Gestantes "do 2º trim" também mascarado e _RE_TEMPO_PRESENCA reconhece trim/q1
    from dataset_analitico.corpus.realizador.validacao import _tem_mencao_temporal
    t_gest_do = "série semanal de influenza A em gestantes do 2º trim"
    anot_gest_do = SimpleNamespace(
        entrada=SimpleNamespace(pergunta=t_gest_do, historico=[]),
        componentes=[SimpleNamespace(id="c0", decisao="clarificar", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=len(t_gest_do), texto=t_gest_do))],
    )
    assert _checar_clarificar_ausencia(bp_gest, anot_gest_do.componentes[0], bp_gest.componentes[0].slots, CONFIG_VALIDACAO_PILOTO, anot_gest_do) is None
    assert _tem_mencao_temporal("casos no 2º trim", "casos no 2o trim")
    assert _tem_mencao_temporal("casos no Q1", "casos no q1")


def test_regressoes_conectivos_coe_ms_e_anos_ancora_documental() -> None:
    from types import SimpleNamespace
    from dataset_analitico.corpus.planejador_blueprints import BlueprintComponenteV7, BlueprintExemploV7
    from dataset_analitico.corpus.recursos.localidades import detectar_vazamento_local_texto
    from dataset_analitico.corpus.realizador.validacao import (
        _checar_coordenacao_explicita_independentes,
        _checar_vazamento_temporal,
        _RE_MARCADORES_DEPENDENCIA,
    )

    # COE do MS institucional em papel fora de MS
    assert detectar_vazamento_local_texto("em que data foi ativado o COE do MS para a COVID-19", "treino") is None
    assert detectar_vazamento_local_texto("casos de dengue no estado do MS em 2022", "treino") is not None

    # Conectivos válidos de dependência e coordenação
    for frase in (
        "e quanto a esses mesmos pacientes qual a renda",
        "e mantendo o foco no recorte inicial apure a faixa etaria",
        "articulando essas duas diretrizes como ficou a coqueluche",
        "e cruze essas duas informacoes na serie semanal",
        "e nesse mesmo contexto calcule a mediana de dias",
        "e ainda sobre o cenario original acompanhe a evolucao",
    ):
        assert any(rx.search(frase) for rx in _RE_MARCADORES_DEPENDENCIA), frase

    anot_indep_adicional = SimpleNamespace(
        entrada=SimpleNamespace(pergunta="Pergunta A? Adicionalmente, pergunta B?", historico=[]),
        componentes=[
            SimpleNamespace(id="c0", decisao="executar", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=10, texto="Pergunta A")),
            SimpleNamespace(id="c1", decisao="executar", trecho=SimpleNamespace(fonte="pergunta", inicio=27, fim=37, texto="pergunta B")),
        ],
    )
    assert _checar_coordenacao_explicita_independentes(anot_indep_adicional) is None

    # Anos/meses citados em ancora_manual.trecho_referencia permitidos apenas dentro do span documental
    bp_doc_ano = BlueprintExemploV7(
        blueprint_id="bp_test_doc_ano",
        papel="treino",
        familia_id="fam_teste_da",
        raiz_id="raiz_teste_da",
        template_id="tpl_teste_da",
        cenario_canonico_id="cen_teste_da",
        decisao_indice="documental",
        aridade=2,
        topologia="independente",
        estilo="formal_institucional",
        canal="email",
        densidade_slots="completa",
        data_referencia="2023-06-24",
        tem_preambulo=False,
        tem_historico=False,
        modo_relacao="explicita",
        eh_ordem_reversa=False,
        par_minimo_id=None,
        origem_dado="sintetico",
        componentes=[
            BlueprintComponenteV7(
                id="c0",
                decisao="documental",
                depende_de=[],
                ordem_discurso=0,
                tem_anafora=False,
                slots={"agravo": "sarampo", "ancora_manual": {"idx_paragrafo": 1841, "trecho_referencia": "Em 2011, o Brasil realizou a quinta campanha."}},
            ),
            BlueprintComponenteV7(
                id="c1",
                decisao="executar",
                depende_de=[],
                ordem_discurso=1,
                tem_anafora=False,
                slots={"agravo": "sarampo", "local": "Paraná", "uf_local": "PR", "periodo": "agosto a novembro de 2021"},
            ),
        ],
    )
    assert _checar_vazamento_temporal(
        bp_doc_ano,
        "Cobertura da campanha de 2011? Casos no PR em agosto a novembro de 2021?",
        [],
        perg_raw="[[c0|Cobertura da campanha de 2011]]? [[c1|Casos no PR em agosto a novembro de 2021]]?",
    ) is None
    assert _checar_vazamento_temporal(
        bp_doc_ano,
        "Cobertura da campanha de 2011? Casos no PR em 2011?",
        [],
        perg_raw="[[c0|Cobertura da campanha de 2011]]? [[c1|Casos no PR em 2011]]?",
    ) == "VAZAMENTO_TEMPORAL_PAPEL"


def test_regressoes_falsos_positivos_vazamento_agravo_e_metrica() -> None:
    from types import SimpleNamespace

    from dataset_analitico.corpus.planejador_blueprints import (
        BlueprintComponenteV7,
        BlueprintExemploV7,
    )
    from dataset_analitico.corpus.realizador import CONFIG_VALIDACAO_PILOTO
    from dataset_analitico.corpus.realizador.validacao import (
        _checar_executar,
        _checar_fidelidade_agravo_componente,
    )
    from dataset_analitico.corpus.recursos.localidades import detectar_vazamento_local_texto

    # 1. GM/MS institucional vs SES/MS real leak
    assert detectar_vazamento_local_texto("Portaria GM/MS 1.102/2022 sobre COVID-19.", "treino") is None
    assert detectar_vazamento_local_texto("Dados da SES/MS sobre febre amarela.", "treino") == "MS"

    # 2. Prefixo de município em bairro_municipio permitido vs vazamento real
    assert (
        detectar_vazamento_local_texto(
            "Casos no bairro Centro, em Caxias do Sul, em 2022.",
            "treino",
            locais_permitidos=("bairro Centro, em Caxias do Sul",),
        )
        is None
    )
    assert (
        detectar_vazamento_local_texto(
            "Casos no bairro Centro, em Vitória da Conquista, em 2022.",
            "treino",
            locais_permitidos=("bairro Centro, em Vitória da Conquista",),
        )
        is None
    )
    assert (
        detectar_vazamento_local_texto(
            "Casos no bairro Centro, em Caxias, em 2022.",
            "treino",
            locais_permitidos=("bairro Centro, em Caxias do Sul",),
        )
        == "bairro centro, em caxias"
    )

    # 3. Mês "março" (com ç) vs município "marco"
    assert detectar_vazamento_local_texto("Nessa cidade de março a abril de 2022.", "treino") is None
    assert detectar_vazamento_local_texto("Casos no município de marco em 2022.", "treino") == "marco"

    # 4. SRAG com anáfora + subgrupo mencionando COVID-19 vs substituição indevida
    bp_srag_covid = BlueprintExemploV7(
        blueprint_id="bp_test_srag_covid",
        papel="treino",
        familia_id="fam_srag_covid",
        raiz_id="raiz_srag_covid",
        template_id="tpl_srag_covid",
        cenario_canonico_id="cen_srag_covid",
        decisao_indice="documental",
        aridade=2,
        topologia="linear",
        estilo="coloquial_tecnico",
        canal="chat",
        densidade_slots="completa",
        data_referencia="2023-06-24",
        tem_preambulo=False,
        tem_historico=False,
        modo_relacao="implicita",
        eh_ordem_reversa=False,
        par_minimo_id=None,
        origem_dado="sintetico",
        componentes=[
            BlueprintComponenteV7(id="c0", decisao="documental", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={"agravo": "SRAG"}),
            BlueprintComponenteV7(
                id="c1",
                decisao="executar",
                depende_de=["c0"],
                ordem_discurso=1,
                tem_anafora=True,
                slots={"agravo": "SRAG", "subgrupo": "pacientes vacinados contra COVID-19", "metrica": "total absoluto de notificações", "local": "Bahia", "periodo": "SE 05 a 08 de 2022"},
            ),
        ],
    )
    anot_srag_ok = SimpleNamespace(
        entrada=SimpleNamespace(pergunta="Como o guia define SRAG? Quantos casos desse agravo na Bahia em vacinados contra COVID-19?", historico=[]),
        componentes=[
            SimpleNamespace(id="c0", decisao="documental", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=24, texto="Como o guia define SRAG")),
            SimpleNamespace(id="c1", decisao="executar", trecho=SimpleNamespace(fonte="pergunta", inicio=26, fim=96, texto="Quantos casos desse agravo na Bahia em vacinados contra COVID-19")),
        ],
    )
    assert _checar_fidelidade_agravo_componente(bp_srag_covid, anot_srag_ok.componentes[1], bp_srag_covid.componentes[1].slots, {"agravo"}, anot_srag_ok) is None
    anot_srag_troca = SimpleNamespace(
        entrada=SimpleNamespace(pergunta="Como o guia define SRAG? Quantos casos de dengue na Bahia em vacinados contra COVID-19?", historico=[]),
        componentes=[
            SimpleNamespace(id="c0", decisao="documental", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=24, texto="Como o guia define SRAG")),
            SimpleNamespace(id="c1", decisao="executar", trecho=SimpleNamespace(fonte="pergunta", inicio=26, fim=95, texto="Quantos casos de dengue na Bahia em vacinados contra COVID-19")),
        ],
    )
    assert _checar_fidelidade_agravo_componente(bp_srag_covid, anot_srag_troca.componentes[1], bp_srag_covid.componentes[1].slots, {"agravo"}, anot_srag_troca) == "AGRAVO_DIVERGENTE_BLUEPRINT"

    # 5. Herança anafórica de métrica idêntica ao ancestral vs omissão sem anáfora
    bp_met_her = BlueprintExemploV7(
        blueprint_id="bp_test_met_her",
        papel="treino",
        familia_id="fam_met_her",
        raiz_id="raiz_met_her",
        template_id="tpl_met_her",
        cenario_canonico_id="cen_met_her",
        decisao_indice="executar",
        aridade=2,
        topologia="linear",
        estilo="formal_institucional",
        canal="chat",
        densidade_slots="completa",
        data_referencia="2023-06-24",
        tem_preambulo=False,
        tem_historico=False,
        modo_relacao="explicita",
        eh_ordem_reversa=False,
        par_minimo_id=None,
        origem_dado="sintetico",
        componentes=[
            BlueprintComponenteV7(id="c0", decisao="executar", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={"agravo": "Zika", "local": "Motuca", "metrica": "série semanal comparada ao ano anterior", "periodo": "SE 12 a 15 de 2023"}),
            BlueprintComponenteV7(id="c1", decisao="executar", depende_de=["c0"], ordem_discurso=1, tem_anafora=True, slots={"agravo": "Zika", "local": "Motuca", "metrica": "série semanal comparada ao ano anterior", "periodo": "SE 12 a 15 de 2023"}),
        ],
    )
    anot_met_ok = SimpleNamespace(
        entrada=SimpleNamespace(pergunta="Série semanal de Zika em Motuca na SE 12 a 15 de 2023? Detalhe esse mesmo indicador.", historico=[]),
        componentes=[
            SimpleNamespace(id="c0", decisao="executar", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=55, texto="Série semanal de Zika em Motuca na SE 12 a 15 de 2023")),
            SimpleNamespace(id="c1", decisao="executar", trecho=SimpleNamespace(fonte="pergunta", inicio=57, fim=86, texto="Detalhe esse mesmo indicador")),
        ],
    )
    assert _checar_executar(bp_met_her, anot_met_ok.componentes[1], bp_met_her.componentes[1].slots, CONFIG_VALIDACAO_PILOTO, anot_met_ok) is None
    anot_met_falta = SimpleNamespace(
        entrada=SimpleNamespace(pergunta="Série semanal de Zika em Motuca na SE 12 a 15 de 2023? Detalhe Zika em Motuca.", historico=[]),
        componentes=[
            SimpleNamespace(id="c0", decisao="executar", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=55, texto="Série semanal de Zika em Motuca na SE 12 a 15 de 2023")),
            SimpleNamespace(id="c1", decisao="executar", trecho=SimpleNamespace(fonte="pergunta", inicio=57, fim=80, texto="Detalhe Zika em Motuca")),
        ],
    )
    assert _checar_executar(bp_met_her, anot_met_falta.componentes[1], bp_met_her.componentes[1].slots, CONFIG_VALIDACAO_PILOTO, anot_met_falta) == "SLOT_METRICA_AUSENTE_TEXTO"


def test_marcadores_dependencia_ampliados_coesao_portugues_e_negativos() -> None:
    """Valida a cobertura ampliada de conectivos anafóricos, sequenciais, tópicos e catafóricos sem falsos positivos."""
    from types import SimpleNamespace

    from dataset_analitico.corpus.planejador_blueprints import BlueprintComponenteV7, BlueprintExemploV7
    from dataset_analitico.corpus.realizador import (
        CONFIG_VALIDACAO_PILOTO,
        _RE_MARCADORES_DEPENDENCIA,
        _checar_modo_relacao_estrutural,
        _normalizar_frase,
    )

    positivos = (
        "quanto a mesma rubeola em Porciuncula",
        "quanto a COVID 19 nesse municipio",
        "com relacao ao agravo desse laudo",
        "sobre o agravo do laudo",
        "no que diz respeito a esses casos",
        "no que tange ao levantamento inicial",
        "no que concerne aquela demanda",
        "no tocante ao pedido anterior",
        "a respeito disso",
        "acerca desse cenario",
        "relativamente a tal recorte",
        "ainda sobre chikungunya",
        "ainda quanto a febre amarela",
        "ainda na rubeola",
        "e ainda falando de malaria",
        "alem disso sobre a febre amarela",
        "tambem sobre esse tema",
        "nesse recorte",
        "para a rubeola nesse mesmo municipio",
        "retomando esse ponto",
        "dando continuidade a essa apuracao",
        "em complemento as informacoes",
        "conforme mencionado anteriormente",
        "empresa supracitada no pedido",
        "pegando gancho nisso",
        "aproveitando esse mesmo cenario",
        "ato continuo",
        "logo apos",
        "posteriormente",
        "dai em diante",
        "ai depois",
        "desse modo",
        "em decorrencia disso",
        "por conta disso",
        "em virtude do exposto",
        "a luz desses dados",
        "posto isso",
        "sob essa otica",
        "nesse caso",
        "com esse objetivo",
        "da mesma forma",
        "em contrapartida a isso",
        "ao passo que",
        "comparando ambos os cenarios",
        "solicitadas adiante",
        "detalhados abaixo",
        "antes dos numeros abaixo sobre arboviroses",
        "mas antes",
    )
    for frase in positivos:
        norm = _normalizar_frase(frase)
        assert any(rx.search(norm) for rx in _RE_MARCADORES_DEPENDENCIA), frase

    negativos = (
        "e ademais veja os casos de dengue",
        "apaga logo os registros",
        "aproveitando o atendimento liste outro tema",
        "mostre obitos",
        "alem disso",
        "por outro lado",
        "quanto mudou em relacao ao ano anterior",
        "Ct abaixo de 30",
        "quantos casos em 2024",
    )
    for frase in negativos:
        norm = _normalizar_frase(frase)
        assert not any(rx.search(norm) for rx in _RE_MARCADORES_DEPENDENCIA), frase

    bp_dep = BlueprintExemploV7(
        blueprint_id="bp_test_amp_dep",
        papel="holdout_externo",
        familia_id="fam_amp_dep",
        raiz_id="raiz_amp_dep",
        template_id="tpl_amp_dep",
        cenario_canonico_id="cen_amp_dep",
        decisao_indice="executar",
        aridade=2,
        topologia="linear",
        estilo="coloquial_tecnico",
        canal="chat",
        densidade_slots="media",
        data_referencia="2026-03-01",
        tem_preambulo=False,
        tem_historico=False,
        modo_relacao="explicita",
        eh_ordem_reversa=False,
        par_minimo_id=None,
        origem_dado="sintetico",
        componentes=[
            BlueprintComponenteV7(id="c0", decisao="executar", depende_de=[], ordem_discurso=0, tem_anafora=False, slots={"agravo": "chikungunya"}),
            BlueprintComponenteV7(id="c1", decisao="executar", depende_de=["c0"], ordem_discurso=1, tem_anafora=True, slots={"agravo": "chikungunya"}),
        ],
    )
    perg_ok = "Quantos casos de chikungunya em 2026? Ainda sobre chikungunya, quanto mudou em relação ao ano anterior?"
    ini_ok = perg_ok.index("quanto mudou")
    anot_ok = SimpleNamespace(
        entrada=SimpleNamespace(pergunta=perg_ok, historico=[]),
        componentes=[
            SimpleNamespace(id="c0", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=36, texto="Quantos casos de chikungunya em 2026")),
            SimpleNamespace(id="c1", trecho=SimpleNamespace(fonte="pergunta", inicio=ini_ok, fim=len(perg_ok) - 1, texto=perg_ok[ini_ok:-1])),
        ],
    )
    assert _checar_modo_relacao_estrutural(bp_dep, anot_ok, CONFIG_VALIDACAO_PILOTO) is None

    perg_fail = "Quantos casos de chikungunya em 2026? Quanto mudou em relação ao ano anterior?"
    ini_fail = perg_fail.index("Quanto mudou")
    anot_fail = SimpleNamespace(
        entrada=SimpleNamespace(pergunta=perg_fail, historico=[]),
        componentes=[
            SimpleNamespace(id="c0", trecho=SimpleNamespace(fonte="pergunta", inicio=0, fim=36, texto="Quantos casos de chikungunya em 2026")),
            SimpleNamespace(id="c1", trecho=SimpleNamespace(fonte="pergunta", inicio=ini_fail, fim=len(perg_fail) - 1, texto=perg_fail[ini_fail:-1])),
        ],
    )
    assert _checar_modo_relacao_estrutural(bp_dep, anot_fail, CONFIG_VALIDACAO_PILOTO) == "CONECTIVO_EXPLICITO_AUSENTE"












