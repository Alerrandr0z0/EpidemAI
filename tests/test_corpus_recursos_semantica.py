"""Testes dos contratos semânticos, disjunção por família e validadores de Blueprint v7."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from dataset_analitico.corpus.acervo_documental import (
    _carregar_fonte_unica,
    carregar_paragrafos_acervo_2024,
    classificar_elegibilidade_bloco,
)
from dataset_analitico.corpus.planejador_blueprints import gerar_blueprints_de_plano
from dataset_analitico.corpus.recursos import (
    AGRAVOS_POR_NOME,
    CATALOGO_LOCALIDADES_META,
    DECISOES_VALIDAS_K5,
    DENSIDADES_SLOTS,
    LOCALIDADES_CATALOGO,
    PAPEIS_OFICIAIS_RECURSOS,
    PERIODOS_DISJUNTOS_POR_PAPEL,
    SUBGRUPOS_CATALOGO,
    SUBGRUPOS_POR_TEXTO,
    TIPOS_AMBIGUIDADE_CLARIFICAR,
    UFS_DISJUNTAS_POR_PAPEL,
    AncoraDocumental,
    ValidadoresRecursos,
    _SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE,
    auditar_particionamento_manuais,
    categorias_ood_para_papel,
    combinacao_executar_compativel,
    detectar_vazamento_local_texto,
    obter_motivos_ood,
    particionar_paragrafos_manuais_por_papel,
    sortear_combinacao_slots,
    sortear_local_estratificado,
)
from dataset_analitico.corpus.desenho import carregar_e_validar_desenho, resolver_plano_testemunha_papel
from dataset_analitico.corpus.tempo_canonico import ENVELOPES_TEMPORAIS_POR_PAPEL, validar_datas_texto_envelope


def _ancora_fake(
    *,
    idx: int = 1,
    agravos: tuple[str, ...] = ("dengue",),
    familia: str = "gvs_v2_2024|dengue",
    papel_destino: str = "treino",
) -> AncoraDocumental:
    return AncoraDocumental(
        ancora_id=f"anc_fake_{idx}",
        idx_paragrafo=idx,
        fonte_id="gvs_v2_2024",
        sha256_fonte="a" * 64,
        secao="DENGUE",
        secao_canonica="dengue",
        familia_documental=familia,
        agravos_compativeis=agravos,
        tema_documental="DENGUE",
        linha_inicio=10,
        texto="Caso suspeito de dengue é todo indivíduo com febre entre dois e sete dias.",
        papel_destino=papel_destino,
    )


def test_papeis_conformes_adr() -> None:
    desenho = json.loads(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json").read_text())
    papeis_desenho = set(desenho["particoes_planejadas"].keys()) | {"dev_cal_limiares"}
    assert set(PAPEIS_OFICIAIS_RECURSOS) == papeis_desenho
    assert set(LOCALIDADES_CATALOGO.keys()) == set(PAPEIS_OFICIAIS_RECURSOS)
    assert set(PERIODOS_DISJUNTOS_POR_PAPEL.keys()) == set(PAPEIS_OFICIAIS_RECURSOS)

    # Sem macrorregiões e com disjunção estrita de UFs, localidades e períodos entre os 6 papéis
    ufs_por_papel = {papel: {loc.uf for loc in locs} for papel, locs in LOCALIDADES_CATALOGO.items()}
    locs_por_papel = {papel: {loc.nome for loc in locs} for papel, locs in LOCALIDADES_CATALOGO.items()}
    pers_por_papel = {papel: set(pers) for papel, pers in PERIODOS_DISJUNTOS_POR_PAPEL.items()}
    for papel, locs in LOCALIDADES_CATALOGO.items():
        assert all(loc.granularidade != "macrorregiao" for loc in locs), papel
        assert not any("últimos" in p.lower() for p in pers_por_papel[papel]), papel

    papeis = list(ufs_por_papel)
    for i, pa in enumerate(papeis):
        for pb in papeis[i + 1 :]:
            assert not (ufs_por_papel[pa] & ufs_por_papel[pb]), f"UF compartilhada entre {pa} e {pb}"
            assert not (locs_por_papel[pa] & locs_por_papel[pb]), f"Localidade compartilhada entre {pa} e {pb}"
            assert not (pers_por_papel[pa] & pers_por_papel[pb]), f"Período compartilhado entre {pa} e {pb}"


def test_documental_exige_ancora_compativel() -> None:
    with pytest.raises(ValueError, match="documental"):
        sortear_combinacao_slots(
            papel="treino",
            decisao="documental",
            densidade="media",
            rng=random.Random(1),
            ancoras_manuais=[],
            cursor_manual=0,
        )

    ancoras = [
        _ancora_fake(idx=10, agravos=("dengue",), familia="gvs_v2_2024|dengue"),
        _ancora_fake(idx=20, agravos=("tuberculose pulmonar",), familia="gvs_v1_2024|tb"),
    ]
    slots, _ = sortear_combinacao_slots(
        papel="treino",
        decisao="documental",
        densidade="media",
        rng=random.Random(7),
        ancoras_manuais=ancoras,
        cursor_manual=0,
        agravo_forcado="tuberculose pulmonar",
    )
    assert slots["agravo"] == "tuberculose pulmonar"
    assert slots["ancora_manual"]["idx_paragrafo"] == 20


def test_clarificar_preserva_ambiguidade() -> None:
    ancoras = [_ancora_fake(papel_destino="dev_interno")]
    observados: set[str] = set()
    for i in range(60):
        densidade = DENSIDADES_SLOTS[i % len(DENSIDADES_SLOTS)]
        slots, _ = sortear_combinacao_slots(
            papel="dev_interno",
            decisao="clarificar",
            densidade=densidade,
            rng=random.Random(100 + i),
            ancoras_manuais=ancoras,
            cursor_manual=0,
        )
        ausente = slots["slot_ausente_ou_ambiguo"]
        observados.add(ausente)
        assert ausente not in slots
        exec_set = set(_SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE[densidade])
        assert (exec_set & set(slots)) < exec_set
    assert {"agravo", "periodo", "local", "metrica", "subgrupo"}.issubset(observados)


def test_decisao_e_densidade_invalidas() -> None:
    ancoras = [_ancora_fake()]
    with pytest.raises(ValueError, match="decisão K5 inválida"):
        sortear_combinacao_slots(
            papel="treino",
            decisao="desconhecida",
            densidade="media",
            rng=random.Random(1),
            ancoras_manuais=ancoras,
            cursor_manual=0,
        )
    with pytest.raises(ValueError, match="densidade de slots inválida"):
        sortear_combinacao_slots(
            papel="treino",
            decisao="executar",
            densidade="super_pesada",
            rng=random.Random(1),
            ancoras_manuais=ancoras,
            cursor_manual=0,
        )
    with pytest.raises(ValueError, match="papel desconhecido"):
        sortear_combinacao_slots(
            papel="dev_cal_ablacao",
            decisao="executar",
            densidade="media",
            rng=random.Random(1),
            ancoras_manuais=ancoras,
            cursor_manual=0,
        )


def test_ood_disjunto_por_familia() -> None:
    for dec in ("nao_respondível", "fora_escopo"):
        fams_treino = {c.familia_ood for c in categorias_ood_para_papel("treino", dec)}
        fams_holdout = {c.familia_ood for c in categorias_ood_para_papel("holdout_externo", dec)}
        fams_reserva = {c.familia_ood for c in categorias_ood_para_papel("reserva_confirmatoria", dec)}
        assert not (fams_treino & fams_holdout), f"Família OOD {dec} vazou treino<->holdout"
        assert not (fams_treino & fams_reserva), f"Família OOD {dec} vazou treino<->reserva"
        assert not (fams_holdout & fams_reserva), f"Família OOD {dec} vazou holdout<->reserva"


def test_ancoras_sem_vazamento() -> None:
    brutos = carregar_paragrafos_acervo_2024(Path("data/dataset_analitico/nlu_unificado/v7/fontes.json"), Path("."))
    assert len(brutos) == 8047
    for b in brutos:
        assert not str(b["texto"]).lstrip().startswith("#")
    por_papel = particionar_paragrafos_manuais_por_papel()
    vistos_ids: set[str] = set()
    vistos_fams: set[str] = set()
    for papel, lista in por_papel.items():
        for a in lista:
            assert a.papel_destino == papel
            assert a.ancora_id not in vistos_ids, f"ancora_id duplicado em {papel}"
            assert a.familia_documental not in vistos_fams, f"familia_documental vazou em {papel}: {a.familia_documental}"
        vistos_ids.update(a.ancora_id for a in lista)
        vistos_fams.update(a.familia_documental for a in lista)


def test_amostragem_reprodutivel() -> None:
    por_papel = particionar_paragrafos_manuais_por_papel()
    desenho = carregar_e_validar_desenho(Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json"))
    plano = resolver_plano_testemunha_papel("dev_interno", desenho.particoes_planejadas["dev_interno"], desenho)
    bp1 = gerar_blueprints_de_plano(papel="dev_interno", plano_papel=plano, ancoras_manuais=por_papel["dev_interno"], seed=99)
    bp2 = gerar_blueprints_de_plano(papel="dev_interno", plano_papel=plano, ancoras_manuais=por_papel["dev_interno"], seed=99)
    assert [b.para_dict() for b in bp1] == [b.para_dict() for b in bp2]


def test_cobertura_recursos() -> None:
    aud = auditar_particionamento_manuais()
    assert aud["sobreposicoes_familia_entre_papeis"] == 0
    assert aud["por_papel"]["treino"]["blocos"] >= 800
    assert aud["por_papel"]["dev_interno"]["blocos"] >= 30
    assert aud["por_papel"]["dev_calibracao"]["blocos"] >= 30
    assert aud["por_papel"]["holdout_externo"]["blocos"] >= 30
    assert aud["por_papel"]["reserva_confirmatoria"]["blocos"] >= 200
    for dec in ("nao_respondível", "fora_escopo"):
        for papel in PAPEIS_OFICIAIS_RECURSOS:
            assert len(categorias_ood_para_papel(papel, dec)) >= 2


def test_ano_referencia_dinamico() -> None:
    ancoras = [_ancora_fake()]
    cats_fut = [
        cod for cod in ("projecao_futura_deterministica", "certeza_estatistica_futura_sazonal")
    ]
    achou = False
    for idx in range(40):
        slots, _ = sortear_combinacao_slots(
            papel="treino",
            decisao="nao_respondível",
            densidade="media",
            rng=random.Random(idx),
            ancoras_manuais=ancoras,
            cursor_manual=0,
            ano_referencia=2031,
        )
        if slots["motivo_impossivel"] in cats_fut:
            assert "2033" in slots["descricao_motivo"]
            assert "2026" not in slots["descricao_motivo"]
            assert slots["ano_referencia"] == 2031
            achou = True
            break
    assert achou


def test_semantica_slots() -> None:
    assert "excesso de internações respiratórias" not in AGRAVOS_POR_NOME["chikungunya"].metricas_compativeis
    assert "taxa de positividade em RT-PCR" not in AGRAVOS_POR_NOME["hanseníase"].metricas_compativeis

    ancoras = [_ancora_fake(agravos=("dengue",), papel_destino="dev_calibracao")]
    for dec in DECISOES_VALIDAS_K5:
        for i in range(15):
            slots, _ = sortear_combinacao_slots(
                papel="dev_calibracao",
                decisao=dec,
                densidade=DENSIDADES_SLOTS[i % len(DENSIDADES_SLOTS)],
                rng=random.Random(300 + i),
                ancoras_manuais=ancoras,
                cursor_manual=i,
            )
            ValidadoresRecursos.validar_slots_semantica(slots, papel="dev_calibracao")

    with pytest.raises(ValueError, match="alocada"):
        ValidadoresRecursos.validar_slots_semantica(
            {
                "decisao": "documental",
                "densidade_slots": "media",
                "tema_documental": "DENGUE",
                "ancora_manual": {"ancora_id": "anc_1", "papel_destino": "treino"},
            },
            papel="holdout_externo",
        )
    with pytest.raises(ValueError, match="incompatível"):
        ValidadoresRecursos.validar_slots_semantica(
            {
                "decisao": "executar",
                "densidade_slots": "media",
                "agravo": "chikungunya",
                "metrica": "excesso de internações respiratórias",
            },
            papel="treino",
        )
    with pytest.raises(ValueError, match="preencheu o próprio atributo"):
        ValidadoresRecursos.validar_slots_semantica(
            {
                "decisao": "clarificar",
                "densidade_slots": "media",
                "tipo_ambiguidade": "ausencia_slot",
                "motivo_ambiguo": "agravo_omitido",
                "slot_ausente_ou_ambiguo": "agravo",
                "agravo": "dengue",
            },
            papel="treino",
        )


def test_trecho_referencia_e_contratos_ativos() -> None:
    texto_longo = (
        "Caso suspeito de dengue é todo indivíduo com febre entre dois e sete dias. "
        + ("Critério adicional de alerta clínico e acompanhamento laboratorial obrigatório. " * 10)
    )
    anc = AncoraDocumental(
        ancora_id="anc_longa",
        idx_paragrafo=99,
        fonte_id="gvs_v2_2024",
        sha256_fonte="a" * 64,
        secao="DENGUE",
        secao_canonica="dengue",
        familia_documental="gvs_v2_2024|dengue",
        agravos_compativeis=("dengue",),
        tema_documental="DENGUE",
        linha_inicio=10,
        texto=texto_longo,
        papel_destino="treino",
    )
    slots, _ = sortear_combinacao_slots(
        papel="treino",
        decisao="documental",
        densidade="media",
        rng=random.Random(1),
        ancoras_manuais=[anc],
        cursor_manual=0,
    )
    trecho = slots["ancora_manual"]["trecho_referencia"]
    assert 320 < len(trecho) <= 1200
    assert trecho.endswith(".")
    ctx = ValidadoresRecursos.construir_contexto_operacional(slots, papel="treino", ano_referencia=2028)
    assert ctx.cenario_canonico_id == "doc|gvs_v2_2024|dengue"
    ood_2030 = dict(obter_motivos_ood("nao_respondível", ano_referencia=2030))
    assert "2032" in ood_2030["projecao_futura_deterministica"]


def test_carregar_fonte_descarrega_antes_de_cabecalho(tmp_path: Path) -> None:
    md_path = tmp_path / "manual.md"
    conteudo = (
        "## SECAO ANTIGA\n"
        "Primeiro parágrafo com quebra PDF\x0cno meio e texto suficientemente longo sobre vigilância de dengue.\n"
        "## SECAO NOVA\n"
        "Segundo parágrafo igualmente longo sobre manejo clínico da chikungunya e sinais de alarme.\n"
    )
    md_path.write_text(conteudo, encoding="utf-8")
    sha = hashlib.sha256(md_path.read_bytes()).hexdigest()
    blocos = _carregar_fonte_unica(
        {"fonte_id": "teste", "titulo": "Teste", "markdown": {"path": "manual.md", "sha256": sha}},
        tmp_path,
    )
    assert len(blocos) == 2
    assert blocos[0]["secao"] == "SECAO ANTIGA"
    assert blocos[0]["linha_inicio"] == 2
    assert blocos[1]["linha_inicio"] == 4
    assert "SECAO NOVA" not in blocos[0]["texto"]
    assert blocos[1]["secao"] == "SECAO NOVA"
    assert "SECAO NOVA" not in blocos[1]["texto"]

    ok_assim, _ = classificar_elegibilidade_bloco(
        "Assim, todos os municípios devem notificar os casos suspeitos ao SINAN em até vinte e quatro horas seguindo integralmente o protocolo clínico oficial."
    )
    assert ok_assim is True
    ok_bib, mot_bib = classificar_elegibilidade_bloco(
        "SILVA, J. Manual de vigilância epidemiológica aplicada em saúde pública no Brasil. Brasília, 2022, v. 2, p. 45-60."
    )
    assert ok_bib is False and mot_bib == "bibliografia_ou_formulario"

    bad_fontes = tmp_path / "fontes_incompletas.json"
    bad_fontes.write_text(json.dumps({"fontes": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="vazio"):
        carregar_paragrafos_acervo_2024(bad_fontes, tmp_path)


def test_slots_minima_conectividade_bloqueio_clarificar_e_exclusao_ancoras() -> None:
    anc_sem_agravo = _ancora_fake(idx=101, agravos=(), familia="gvs_v2_2024|geral", papel_destino="dev_interno")
    anc_com_agravo_a = _ancora_fake(idx=102, agravos=("dengue",), familia="gvs_v2_2024|dengue_a", papel_destino="dev_interno")
    anc_com_agravo_b = _ancora_fake(idx=103, agravos=("sarampo",), familia="gvs_v1_2024|sarampo_b", papel_destino="dev_interno")
    ancoras = [anc_sem_agravo, anc_com_agravo_a, anc_com_agravo_b]

    # (a) executar/minima sempre inclui periodo
    slots_min, _ = sortear_combinacao_slots(
        papel="dev_interno",
        decisao="executar",
        densidade="minima",
        rng=random.Random(11),
        ancoras_manuais=ancoras,
        cursor_manual=0,
    )
    assert isinstance(slots_min.get("periodo"), str) and slots_min["periodo"].strip()
    env_dev = ENVELOPES_TEMPORAIS_POR_PAPEL["dev_interno"]
    assert slots_min["data_referencia"] == env_dev.data_referencia.isoformat()
    assert env_dev.inicio.isoformat() <= slots_min["periodo_canonico"]["inicio"] <= slots_min["periodo_canonico"]["fim"] <= env_dev.fim.isoformat()
    assert validar_datas_texto_envelope(f"Casos em {slots_min['periodo']}", "dev_interno") is None
    assert "local" not in slots_min

    # (b) no_conectado_dag impede assunto_fora_saude_publica e exige agravos_compativeis em documental
    for seed in range(25):
        slots_fe, _ = sortear_combinacao_slots(
            papel="dev_interno",
            decisao="fora_escopo",
            densidade="media",
            rng=random.Random(seed),
            ancoras_manuais=ancoras,
            cursor_manual=0,
            no_conectado_dag=True,
        )
        assert slots_fe["motivo_fora_escopo"] != "assunto_fora_saude_publica"
        assert "agravo" in slots_fe

    slots_doc, _ = sortear_combinacao_slots(
        papel="dev_interno",
        decisao="documental",
        densidade="media",
        rng=random.Random(5),
        ancoras_manuais=ancoras,
        cursor_manual=0,
        no_conectado_dag=True,
    )
    assert slots_doc["ancora_manual"]["idx_paragrafo"] != 101
    assert "agravo" in slots_doc

    # (c) slots_bloqueados_clarificar impede omitir atributos ja herdados
    for seed in range(20):
        slots_cl, _ = sortear_combinacao_slots(
            papel="dev_interno",
            decisao="clarificar",
            densidade="media",
            rng=random.Random(seed),
            ancoras_manuais=ancoras,
            cursor_manual=0,
            slots_bloqueados_clarificar={"agravo", "local", "periodo"},
        )
        assert slots_cl["slot_ausente_ou_ambiguo"] == "metrica"

    # (d) ancoras_excluidas evita repetir a mesma ancora quando ha alternativa
    slots_excl, _ = sortear_combinacao_slots(
        papel="dev_interno",
        decisao="documental",
        densidade="media",
        rng=random.Random(3),
        ancoras_manuais=ancoras,
        cursor_manual=0,
        no_conectado_dag=True,
        ancoras_excluidas={anc_com_agravo_a.ancora_id},
    )
    assert slots_excl["ancora_manual"]["ancora_id"] == anc_com_agravo_b.ancora_id


def test_catalogo_ibge_estratificado_sem_hardcode() -> None:
    assert CATALOGO_LOCALIDADES_META["total_ufs"] == 27
    assert CATALOGO_LOCALIDADES_META["total_municipios"] >= 5570
    assert CATALOGO_LOCALIDADES_META["total_bairros"] >= 17000
    assert CATALOGO_LOCALIDADES_META["sha256_conteudo"]

    nomes_holdout = {loc.nome for loc in LOCALIDADES_CATALOGO["holdout_externo"]}
    nomes_treino = {loc.nome for loc in LOCALIDADES_CATALOGO["treino"]}
    assert "Mossoró" in nomes_holdout
    assert "bairro Nova Betânia, em Mossoró" in nomes_holdout
    assert "Mossoró" not in nomes_treino
    assert "bairro Nova Betânia, em Mossoró" not in nomes_treino

    bairros_holdout = [loc for loc in LOCALIDADES_CATALOGO["holdout_externo"] if loc.granularidade == "bairro"]
    bairros_treino = [loc for loc in LOCALIDADES_CATALOGO["treino"] if loc.granularidade == "bairro"]
    assert len(bairros_holdout) >= 300
    assert len(bairros_treino) >= 500

    for papel in ("treino", "holdout_externo"):
        rng = random.Random(20261122)
        amostras = [sortear_local_estratificado(papel, rng) for _ in range(1000)]
        cont: dict[str, int] = {}
        muns_dist: set[str] = set()
        for a in amostras:
            cont[a.granularidade] = cont.get(a.granularidade, 0) + 1
            if a.granularidade in {"municipio", "bairro", "bairro_municipio"}:
                muns_dist.add(a.municipio_pai or a.nome)
        for gran in ("estado", "bairro", "bairro_municipio"):
            assert cont.get(gran, 0) >= 100
        assert cont.get("municipio", 0) >= 350
        if papel == "treino":
            assert len(muns_dist) >= 150

    s1, _ = sortear_combinacao_slots(
        papel="holdout_externo",
        decisao="executar",
        densidade="media",
        rng=random.Random(99),
        ancoras_manuais=[],
        cursor_manual=0,
    )
    s2, _ = sortear_combinacao_slots(
        papel="holdout_externo",
        decisao="executar",
        densidade="media",
        rng=random.Random(99),
        ancoras_manuais=[],
        cursor_manual=0,
    )
    assert s1 == s2
    assert "granularidade_local" in s1
    assert s1["granularidade_local"] in {"estado", "municipio", "bairro", "bairro_municipio"}


def test_regiao_norte_matriz_clamber_ood_e_zero_io_import() -> None:
    assert "PA" in UFS_DISJUNTAS_POR_PAPEL["treino"]
    nomes_treino = {loc.nome for loc in LOCALIDADES_CATALOGO["treino"]}
    assert "Belém/PA" in nomes_treino
    assert "Abaetetuba" in nomes_treino

    # Matriz de compatibilidade: bloqueia UTIxUTI, taxa em bairro e taxa em subgrupo sem denominador
    ok_uti, mot_uti = combinacao_executar_compativel(
        "SRAG", "proporção de internações em UTI", subgrupo="casos hospitalizados em leito de UTI",
    )
    assert not ok_uti and "redundância" in str(mot_uti)
    ok_b, mot_b = combinacao_executar_compativel(
        "dengue", "incidência acumulada", granularidade_local="bairro_municipio",
    )
    assert not ok_b and "denominador" in str(mot_b)
    ok_sub, mot_sub = combinacao_executar_compativel(
        "COVID-19", "taxa de mortalidade por 100 mil habitantes", subgrupo="profissionais de saúde",
    )
    assert not ok_sub and "denominador" in str(mot_sub)

    # CLAMBER + unicidade cross-density + OOD near/far
    ancoras = [_ancora_fake(papel_destino="treino")]
    tipos_obs: set[str] = set()
    conjuntos_exec = {frozenset(v) for v in _SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE.values()}
    for idx in range(120):
        dens = DENSIDADES_SLOTS[idx % len(DENSIDADES_SLOTS)]
        slots, _ = sortear_combinacao_slots(
            papel="treino",
            decisao="clarificar",
            densidade=dens,
            rng=random.Random(500 + idx),
            ancoras_manuais=ancoras,
            cursor_manual=0,
        )
        tipos_obs.add(slots["tipo_ambiguidade"])
        preenchidos = frozenset(k for k in ("agravo", "metrica", "local", "periodo", "subgrupo") if k in slots)
        if slots["tipo_ambiguidade"] == "ausencia_slot":
            assert preenchidos not in conjuntos_exec
            assert "n_interpretacoes" not in slots
        else:
            assert int(slots["n_interpretacoes"]) >= 2
            assert len(slots["leituras_possiveis"]) >= 2
    assert tipos_obs == set(TIPOS_AMBIGUIDADE_CLARIFICAR)

    with pytest.raises(ValueError, match="slot defaultável"):
        ValidadoresRecursos.validar_slots_semantica(
            {
                "decisao": "clarificar",
                "densidade_slots": "media",
                "tipo_ambiguidade": "ausencia_slot",
                "motivo_ambiguo": "localidade_ambigua",
                "slot_ausente_ou_ambiguo": "local",
                "agravo": "dengue",
                "metrica": "número de óbitos confirmados",
                "periodo": "SE 01 a 05 de 2022",
            },
            papel="treino",
        )

    for dec in ("nao_respondível", "fora_escopo"):
        for papel in ("treino", "holdout_externo", "reserva_confirmatoria"):
            dists = {c.distancia_ood for c in categorias_ood_para_papel(papel, dec)}
            assert dists == {"near", "far"}

    slots_exec_min, _ = sortear_combinacao_slots(
        papel="treino",
        decisao="executar",
        densidade="minima",
        rng=random.Random(42),
        ancoras_manuais=ancoras,
        cursor_manual=0,
    )
    assert slots_exec_min["cenario_canonico_id"].endswith("|nacional")

    slots_ood_excl, _ = sortear_combinacao_slots(
        papel="holdout_externo",
        decisao="fora_escopo",
        densidade="media",
        rng=random.Random(7),
        ancoras_manuais=ancoras,
        cursor_manual=0,
        motivos_ood_excluidos={"laudo_pericial_trabalhista_individual"},
    )
    assert slots_ood_excl["motivo_fora_escopo"] == "suporte_ti_acesso"

    # Zero leitura de disco do catalogo IBGE no import dos modulos v7
    codigo = (
        "import sys; opens=[]\n"
        "sys.addaudithook(lambda e,a: opens.append(str(a[0])) if e=='open' else None)\n"
        "import dataset_analitico.corpus.tempo_canonico\n"
        "import dataset_analitico.corpus.recursos\n"
        "import dataset_analitico.corpus.planejador_blueprints\n"
        "import dataset_analitico.corpus.realizador\n"
        "import dataset_analitico.corpus.lotes_cli\n"
        "import dataset_analitico.corpus.filtro_qualidade\n"
        "assert not any('catalogo_localidades_ibge.json' in p for p in opens), opens\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", codigo],
        env={**os.environ, "PYTHONPATH": "src:experiments"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_subgrupos_quatro_camadas_schemas_e_mascara_lexical() -> None:
    assert len(SUBGRUPOS_POR_TEXTO) == len(SUBGRUPOS_CATALOGO)
    camadas = {sg.camada for sg in SUBGRUPOS_CATALOGO}
    assert camadas == {"A_comum", "B_sinan", "C_arbovirose", "D_sivep"}

    # Schema: TPAUTOCTO e DOENCA_TRA fora de respiratorio; PUERPERA/POV_CT/UTI/SUPORT_VEN so em respiratorio
    for resp_ag in ("SRAG", "influenza A", "COVID-19", "vírus sincicial respiratório (VSR)"):
        subs = set(AGRAVOS_POR_NOME[resp_ag].subgrupos_compativeis)
        assert "casos autóctones do município" not in subs
        assert "casos relacionados ao trabalho" not in subs
        assert "membros de povos e comunidades tradicionais" in subs
        assert "casos hospitalizados em leito de UTI" in subs
        assert combinacao_executar_compativel(resp_ag, "proporção de internações em UTI")[0]

    for sinan_ag in ("dengue", "chikungunya", "Zika", "hanseníase", "malária", "tuberculose pulmonar"):
        subs = set(AGRAVOS_POR_NOME[sinan_ag].subgrupos_compativeis)
        assert "casos autóctones do município" in subs
        assert "casos relacionados ao trabalho" in subs
        assert "membros de povos e comunidades tradicionais" not in subs
        assert "puérperas até 45 dias pós-parto" not in subs
        assert "casos hospitalizados em leito de UTI" not in subs
        assert "pacientes em suporte ventilatório invasivo" not in subs
        assert not combinacao_executar_compativel(sinan_ag, "proporção de internações em UTI")[0]

    # CS_ZONA fora de dengue/chik/Zika e 7 comorbidades + hospitaliz em dengue/chik (fora de Zika)
    for arbo in ("dengue", "chikungunya", "Zika"):
        subs = set(AGRAVOS_POR_NOME[arbo].subgrupos_compativeis)
        assert "residentes em zona urbana" not in subs
        assert "profissionais de saúde" in subs
    assert "residentes em zona urbana" in AGRAVOS_POR_NOME["SRAG"].subgrupos_compativeis
    assert "residentes em zona urbana" in AGRAVOS_POR_NOME["leptospirose"].subgrupos_compativeis

    for comorb in (
        "pacientes com diabetes mellitus",
        "pacientes com doença hematológica",
        "pacientes com hepatopatia",
        "pacientes com doença renal crônica",
        "pacientes com hipertensão arterial",
        "pacientes com doença ácido-péptica",
        "pacientes com doença autoimune",
        "casos que evoluíram com hospitalização",
    ):
        assert comorb in AGRAVOS_POR_NOME["dengue"].subgrupos_compativeis
        assert comorb in AGRAVOS_POR_NOME["chikungunya"].subgrupos_compativeis
        assert comorb not in AGRAVOS_POR_NOME["Zika"].subgrupos_compativeis

    assert not combinacao_executar_compativel("Zika", "taxa de letalidade hospitalar")[0]
    assert not combinacao_executar_compativel("Zika", "taxa de positividade em RT-PCR")[0]
    assert "casos de dengue com sorotipo DENV-1" in AGRAVOS_POR_NOME["dengue"].subgrupos_compativeis
    assert "casos de dengue com sorotipo DENV-1" not in AGRAVOS_POR_NOME["chikungunya"].subgrupos_compativeis
    assert "casos de chikungunya na fase crônica" in AGRAVOS_POR_NOME["chikungunya"].subgrupos_compativeis
    assert "casos de chikungunya na fase crônica" not in AGRAVOS_POR_NOME["dengue"].subgrupos_compativeis

    # Malária sem clínico-epidemiológico; TB/hanseníase sem critério; VSR restrito
    assert "casos confirmados por critério laboratorial" in AGRAVOS_POR_NOME["malária"].subgrupos_compativeis
    assert "casos confirmados por critério clínico-epidemiológico" not in AGRAVOS_POR_NOME["malária"].subgrupos_compativeis
    assert "casos confirmados por critério laboratorial" not in AGRAVOS_POR_NOME["tuberculose pulmonar"].subgrupos_compativeis
    assert "casos confirmados por critério laboratorial" not in AGRAVOS_POR_NOME["hanseníase"].subgrupos_compativeis
    subs_vsr = set(AGRAVOS_POR_NOME["vírus sincicial respiratório (VSR)"].subgrupos_compativeis)
    for proibido_vsr in ("gestantes", "pessoas com ensino superior", "puérperas até 45 dias pós-parto", "pacientes tabagistas", "profissionais de saúde"):
        assert proibido_vsr not in subs_vsr

    # Tautologias, faixas etarias estreitas e denominadores
    for estreita in (
        "menores de 1 ano",
        "crianças de 1 a 4 anos",
        "crianças menores de 5 anos",
        "crianças de 5 a 11 anos",
        "adolescentes de 12 a 17 anos",
        "idosos com 80 anos ou mais",
    ):
        assert not combinacao_executar_compativel("SRAG", "distribuição por faixa etária", subgrupo=estreita)[0]
    assert combinacao_executar_compativel("SRAG", "distribuição por faixa etária", subgrupo="adultos de 18 a 59 anos")[0]
    assert combinacao_executar_compativel("SRAG", "distribuição por faixa etária", subgrupo="idosos acima de 60 anos")[0]
    assert not combinacao_executar_compativel("SRAG", "proporção de internações em UTI", subgrupo="pacientes em suporte ventilatório invasivo")[0]
    assert not combinacao_executar_compativel("dengue", "taxa de positividade em RT-PCR", subgrupo="casos de dengue com sorotipo DENV-2")[0]
    assert not combinacao_executar_compativel("dengue", "taxa de positividade em RT-PCR", subgrupo="casos confirmados por critério laboratorial")[0]
    assert combinacao_executar_compativel("SRAG", "incidência acumulada", subgrupo="residentes em zona urbana")[0]
    assert not combinacao_executar_compativel("SRAG", "incidência acumulada", subgrupo="residentes em zona periurbana")[0]

    # Amostragem 2-estagios nao deixa comorbidades engolirem dimensoes demograficas em SRAG
    ancoras = [_ancora_fake(papel_destino="treino")]
    dims_demo = {"sexo", "faixa_etaria", "raca_cor", "escolaridade", "gestacao", "zona"}
    n_demo = 0
    for idx in range(200):
        sl, _ = sortear_combinacao_slots(
            papel="treino",
            decisao="executar",
            densidade="completa",
            rng=random.Random(900 + idx),
            ancoras_manuais=ancoras,
            cursor_manual=0,
            agravo_forcado="SRAG",
        )
        if SUBGRUPOS_POR_TEXTO[sl["subgrupo"]].dimensao in dims_demo:
            n_demo += 1
    assert n_demo >= 60, f"Amostragem 2-estagios insuficiente para demografia: {n_demo}/200"

    # Falsos positivos do piloto resolvidos por mascaramento de localidades validas do papel/blueprint
    assert detectar_vazamento_local_texto("no bairro Lagoa do Tigre Sul nas últimas 4 semanas", "dev_cal_limiares", locais_permitidos=("bairro Lagoa do Tigre Sul",)) is None
    assert detectar_vazamento_local_texto("em Alto da Esperança no 3º trimestre", "dev_cal_limiares", locais_permitidos=("bairro Alto da Esperança",)) is None
    assert detectar_vazamento_local_texto("evolução semanal em Juazeiro do Norte", "dev_cal_limiares") is None
    assert detectar_vazamento_local_texto("notificações no bairro São José, em Brejo da Madre de Deus", "dev_cal_limiares", locais_permitidos=("bairro São José, em Brejo da Madre de Deus",)) is None
    assert detectar_vazamento_local_texto("casos em Juazeiro", "dev_cal_limiares") is not None
    assert detectar_vazamento_local_texto("no bairro São José, em Campinas", "dev_cal_limiares") is not None


def test_revisoes_finais_ood_subgrupos_e_rng_isolado() -> None:
    from dataset_analitico.corpus.recursos import (
        CATEGORIAS_OOD_CATALOGO,
        EXCLUSOES_METRICA_SUBGRUPO,
        SUBGRUPOS_CATALOGO,
        _sortear_subgrupo_dois_estagios,
        combinacao_executar_compativel,
    )

    # 1. Ajustes no catálogo OOD
    cats_por_cod = {c.codigo: c for c in CATEGORIAS_OOD_CATALOGO}
    assert "rastreamento_genomico_cepa_individual" not in cats_por_cod
    assert "biomarcadores_prontuario_ct_ausente" in cats_por_cod
    ct_ood = cats_por_cod["biomarcadores_prontuario_ct_ausente"]
    assert ct_ood.decisao_alvo == "nao_respondível"
    assert ct_ood.familia_ood == "biomarcador_quantitativo_prontuario"
    assert "holdout_externo" in ct_ood.papeis_autorizados
    assert "ciclo Ct" in ct_ood.descricao_template

    priv = cats_por_cod["variavel_privada_nao_notificada"]
    assert "escolaridade detalhada" not in priv.descricao_template
    assert "dados bancários" in priv.descricao_template

    # 2. Renderização de ano_futuro: max(ano_referencia, 2026) + 2
    cat_fut = cats_por_cod["projecao_futura_deterministica"]
    assert "2028" in cat_fut.renderizar_descricao(2023)
    assert "2025" not in cat_fut.renderizar_descricao(2023)
    assert "2028" in cat_fut.renderizar_descricao(2024)
    assert "2026" not in cat_fut.renderizar_descricao(2024)
    assert "2028" in cat_fut.renderizar_descricao(2026)
    assert "2031" in cat_fut.renderizar_descricao(2029)

    # 3. Dimensão unificada "comorbidade" nas camadas C e D
    comorbs_arbo = [
        "pacientes com doença hematológica",
        "pacientes com hepatopatia",
        "pacientes com hipertensão arterial",
        "pacientes com doença ácido-péptica",
        "pacientes com doença autoimune",
    ]
    for c_txt in comorbs_arbo:
        sg = next(s for s in SUBGRUPOS_CATALOGO if s.texto == c_txt)
        assert sg.dimensao == "comorbidade", f"{c_txt} deve ter dimensao='comorbidade'"
        assert sg.camada == "C_arbovirose"

    comorbs_sivep = [
        "pacientes com comorbidades cardiovasculares",
        "pacientes com doença hematológica crônica",
        "pessoas com síndrome de Down",
        "pacientes com doença hepática crônica",
        "pacientes com asma",
        "pacientes com diabetes mellitus",
        "pacientes com doença neurológica crônica",
        "pacientes com pneumopatia crônica",
        "pessoas vivendo com imunossupressão",
        "pacientes com doença renal crônica",
        "pacientes com obesidade",
        "pacientes tabagistas",
    ]
    for s_txt in comorbs_sivep:
        sg = next(s for s in SUBGRUPOS_CATALOGO if s.texto == s_txt)
        assert sg.dimensao == "comorbidade", f"{s_txt} deve ter dimensao='comorbidade'"
        assert sg.camada == "D_sivep"

    # 4. Bloqueio de taxa de letalidade hospitalar em hospitalização
    assert not combinacao_executar_compativel(
        "dengue",
        "taxa de letalidade hospitalar",
        subgrupo="casos que evoluíram com hospitalização",
    )[0]
    assert not combinacao_executar_compativel(
        "chikungunya",
        "taxa de letalidade hospitalar",
        subgrupo="casos que evoluíram com hospitalização",
    )[0]
    assert "casos que evoluíram com hospitalização" in EXCLUSOES_METRICA_SUBGRUPO["taxa de letalidade hospitalar"]

    # 5. Isolamento do RNG em _sortear_subgrupo_dois_estagios: zero consumo do RNG global
    rng_teste = random.Random(42)
    estado_antes = rng_teste.getstate()
    sub_1 = _sortear_subgrupo_dois_estagios("dengue", "taxa de positividade em RT-PCR", "municipio", rng_teste)
    estado_depois = rng_teste.getstate()
    assert estado_antes == estado_depois, "RNG global não deve ser avançado por _sortear_subgrupo_dois_estagios"
    assert sub_1 is not None

    # Determinismo
    rng_rep = random.Random(42)
    sub_2 = _sortear_subgrupo_dois_estagios("dengue", "taxa de positividade em RT-PCR", "municipio", rng_rep)
    assert sub_1 == sub_2


def test_schema_export_bairro_clarificar_e_vigencia_periodo_texto() -> None:
    from datetime import date
    from dataset_analitico.corpus.recursos import (
        AGRAVOS_SEM_BAIRRO_EXPORT,
        GRANULARIDADES_BAIRRO,
        SUBGRUPOS_POR_TEXTO,
    )

    # 1. Arboviroses SINAN-Online bloqueadas em granularidade de bairro, preservando erro de denominador para taxas
    for ag in ("dengue", "chikungunya", "Zika"):
        assert ag in AGRAVOS_SEM_BAIRRO_EXPORT
        for gran in GRANULARIDADES_BAIRRO:
            ok_cnt, mot_cnt = combinacao_executar_compativel(
                ag, "total absoluto de notificações", granularidade_local=gran,
            )
            assert not ok_cnt and "NM_BAIRRO" in str(mot_cnt)
    ok_taxa_b, mot_taxa_b = combinacao_executar_compativel(
        "dengue", "incidência acumulada", granularidade_local="bairro_municipio",
    )
    assert not ok_taxa_b and "denominador" in str(mot_taxa_b)

    # 2. SINAN-NET sem mediana coleta/letalidade hospitalar; respiratorios + dengue/chik com ambas
    for sinan_net in (
        "hepatite A",
        "hepatite B",
        "sarampo",
        "malária",
        "tuberculose pulmonar",
        "febre amarela",
        "coqueluche",
        "meningite meningocócica",
        "leptospirose",
    ):
        mets = AGRAVOS_POR_NOME[sinan_net].metricas_compativeis
        assert "mediana de dias entre sintomas e coleta" not in mets
        assert "taxa de letalidade hospitalar" not in mets
    for com_lab_hosp in ("SRAG", "influenza A", "COVID-19", "vírus sincicial respiratório (VSR)", "dengue", "chikungunya"):
        mets = AGRAVOS_POR_NOME[com_lab_hosp].metricas_compativeis
        assert "mediana de dias entre sintomas e coleta" in mets
        assert "taxa de letalidade hospitalar" in mets

    # 3. Vigência reinfecção COVID: bloqueada em 2020, liberada a partir de 2021
    sg_reinf = "casos de possível reinfecção por COVID-19"
    assert not combinacao_executar_compativel(
        "COVID-19", "total absoluto de notificações", subgrupo=sg_reinf, inicio_periodo=date(2020, 12, 1),
    )[0]
    assert combinacao_executar_compativel(
        "COVID-19", "total absoluto de notificações", subgrupo=sg_reinf, inicio_periodo=date(2021, 1, 10),
    )[0]

    # 4. Clarificar/completa nunca sorteia taxa populacional em bairro nem vaza agravo no subgrupo
    for seed in range(300):
        slots, _ = sortear_combinacao_slots(
            papel="treino",
            decisao="clarificar",
            densidade="completa",
            rng=random.Random(seed),
            ancoras_manuais=[],
            cursor_manual=0,
        )
        if slots.get("granularidade_local") in GRANULARIDADES_BAIRRO:
            assert slots.get("metrica") not in {"incidência acumulada", "taxa de mortalidade por 100 mil habitantes"}
        if slots.get("slot_ausente_ou_ambiguo") == "agravo" and slots.get("subgrupo"):
            assert SUBGRUPOS_POR_TEXTO[slots["subgrupo"]].camada == "A_comum"

    # 5. Validações estáticas de clarificar e fallback temporal por slots["periodo"]
    with pytest.raises(ValueError, match="denominador"):
        ValidadoresRecursos.validar_slots_semantica(
            {
                "decisao": "clarificar",
                "densidade_slots": "media",
                "tipo_ambiguidade": "ausencia_slot",
                "motivo_ambiguo": "agravo_omitido",
                "slot_ausente_ou_ambiguo": "agravo",
                "metrica": "incidência acumulada",
                "local": "bairro Jardim Paulista",
                "granularidade_local": "bairro",
                "periodo": "março de 2022",
            },
            papel="treino",
        )

    with pytest.raises(ValueError, match="camada"):
        ValidadoresRecursos.validar_slots_semantica(
            {
                "decisao": "clarificar",
                "densidade_slots": "completa",
                "tipo_ambiguidade": "ausencia_slot",
                "motivo_ambiguo": "agravo_omitido",
                "slot_ausente_ou_ambiguo": "agravo",
                "metrica": "total absoluto de notificações",
                "local": "São Paulo",
                "granularidade_local": "estado",
                "periodo": "março de 2022",
                "subgrupo": "casos de dengue com sinais de alarme",
            },
            papel="treino",
        )

    with pytest.raises(ValueError, match="anacrônico"):
        ValidadoresRecursos.validar_slots_semantica(
            {
                "decisao": "executar",
                "densidade_slots": "completa",
                "agravo": "COVID-19",
                "metrica": "total absoluto de notificações",
                "subgrupo": "pacientes com dose de reforço bivalente contra COVID-19",
                "local": "São Paulo",
                "periodo": "SE 02 a 05 de 2021",
            },
            papel="treino",
        )

    # Clarificar com slot_alvo='periodo': usa teto env.fim do papel
    slots_clar_biv_ok = {
        "decisao": "clarificar",
        "densidade_slots": "completa",
        "tipo_ambiguidade": "ausencia_slot",
        "motivo_ambiguo": "periodo_indefinido",
        "slot_ausente_ou_ambiguo": "periodo",
        "agravo": "COVID-19",
        "metrica": "total absoluto de notificações",
        "local": "São Paulo",
        "granularidade_local": "estado",
        "subgrupo": "pacientes com dose de reforço bivalente contra COVID-19",
    }
    ValidadoresRecursos.validar_slots_semantica(slots_clar_biv_ok, papel="treino")
    with pytest.raises(ValueError, match="anacrônico"):
        ValidadoresRecursos.validar_slots_semantica(
            {**slots_clar_biv_ok, "local": "Pernambuco"},
            papel="dev_cal_limiares",
        )


def test_ancoragem_documental_separa_multi_etiologicos_e_bloqueia_diferenciais() -> None:
    from dataset_analitico.corpus.recursos.ancoras_documentais import _identificar_agravos_compativeis

    assert "meningite" in AGRAVOS_POR_NOME["meningite meningocócica"].aliases_busca
    assert "meningite" not in AGRAVOS_POR_NOME["meningite meningocócica"].aliases_ancoragem_documental
    assert "hepatites virais" in AGRAVOS_POR_NOME["hepatite A"].aliases_busca
    assert "hepatites virais" not in AGRAVOS_POR_NOME["hepatite A"].aliases_ancoragem_documental
    assert "hepatites virais" in AGRAVOS_POR_NOME["hepatite B"].aliases_busca
    assert "hepatites virais" not in AGRAVOS_POR_NOME["hepatite B"].aliases_ancoragem_documental

    # Negativos multi-etiológicos / capítulos não modelados / diagnóstico diferencial cross-doença
    assert _identificar_agravos_compativeis(
        "AGENTE ETIOLÓGICO",
        "MENINGITE POR OUTRAS ETIOLOGIAS",
        "Destacam-se fungos Cryptococcus neoformans.",
    ) == ()
    assert _identificar_agravos_compativeis(
        "PERÍODO DE TRANSMISSIBILIDADE",
        "HEPATITES VIRAIS",
        "Na hepatite C, a detecção do HCV-RNA está relacionada à viremia.",
    ) == ()
    assert _identificar_agravos_compativeis(
        "DIAGNÓSTICO DIFERENCIAL",
        "Hepatite E (Quadro 6)",
        "Devem ser consideradas dengue, febre amarela, leptospirose e malária.",
    ) == ()
    assert _identificar_agravos_compativeis(
        "Hepatite D (Quadro 5)",
        "Hepatite D (Quadro 5)",
        "Coinfecção de vírus delta e hepatite B.",
    ) == ()
    assert _identificar_agravos_compativeis(
        "AGENTES ETIOLÓGICOS",
        "MENINGITES VIRAIS",
        "Agentes virais como sarampo e enterovírus.",
    ) == ()
    assert _identificar_agravos_compativeis(
        "Sífilis adquirida",
        "Sífilis adquirida",
        "Oferecer vacinação para hepatite A e hepatite B e testagem para sífilis.",
    ) == ()
    assert _identificar_agravos_compativeis(
        "DIAGNÓSTICO DIFERENCIAL",
        "EXAMES COMPLEMENTARES GERAIS",
        "Na fase aguda considerar dengue, febre amarela e hepatite A.",
    ) == ()

    # Vetorial: bloqueia biossegurança vacinal de hepatite B e preserva arbovirose
    assert _identificar_agravos_compativeis(
        "ROTEIRO BÁSICO DE INVESTIGAÇÃO ENTOMOLÓGICA",
        "ROTEIRO BÁSICO DE INVESTIGAÇÃO ENTOMOLÓGICA",
        "Equipe imunizada contra febre amarela, hepatite B e tétano para captura de vetores.",
    ) == ("febre amarela",)

    # Positivos autênticos
    assert _identificar_agravos_compativeis(
        "SUSCETIBILIDADE, VULNERABILIDADE E IMUNIDADE",
        "DOENÇA MENINGOCÓCICA",
        "Maior risco em menores de 5 anos.",
    ) == ("meningite meningocócica",)
    assert _identificar_agravos_compativeis(
        "QUADRO 2",
        "HEPATITES VIRAIS",
        "Pesquisa de anti-HAV IgM confirma infecção recente pelo vírus da hepatite A.",
    ) == ("hepatite A",)
    assert _identificar_agravos_compativeis(
        "CASO CONFIRMADO DE HEPATITE B",
        "HEPATITES VIRAIS",
        "Indivíduo com HBsAg reagente ou anti-HBc IgM reagente.",
    ) == ("hepatite B",)


def test_detectar_vazamento_local_respeita_fronteira_de_pontuacao() -> None:
    from dataset_analitico.corpus.recursos import detectar_vazamento_local_texto

    # Sem falso positivo após pontuação seguida de maiúscula em município composto do próprio papel
    assert (
        detectar_vazamento_local_texto(
            "Consegue puxar os casos em Santana do Cariri? Verifica também os dados.",
            "dev_cal_limiares",
        )
        is None
    )
    assert (
        detectar_vazamento_local_texto(
            "Evolução em Juazeiro do Norte? Verifica também.",
            "dev_cal_limiares",
        )
        is None
    )
    assert (
        detectar_vazamento_local_texto(
            "Notificações em Juazeiro do Norte. Em seguida confira o guia.",
            "dev_cal_limiares",
        )
        is None
    )

    # Sem falso negativo: vazamento real antes de '? Verifica' segue bloqueado
    assert detectar_vazamento_local_texto("Casos em Savassi? Verifica também.", "holdout_externo") is not None
    assert (
        detectar_vazamento_local_texto(
            "Notificações no bairro Savassi? Verifica também.",
            "holdout_externo",
        )
        == "bairro savassi"
    )

    # Sem mascaramento espúrio cruzando pontuação de frase
    assert detectar_vazamento_local_texto("Avaliação boa. Viagem para Juazeiro.", "dev_cal_limiares") is not None


def test_localidades_siglas_prop_uf_isolada_contiguidade_e_hifen_apostrofo() -> None:
    from dataset_analitico.corpus.recursos import detectar_qualquer_local_texto
    from dataset_analitico.corpus.recursos.localidades import (
        _RE_BAIRRO_MUN_PAR,
        _RE_MUN_UF,
        _detectar_mun_uf_proibido,
    )

    # 1.1: Sem mascaramento espúrio por siglas_prop ("se" em reserva_confirmatoria) ou SE 05
    assert detectar_vazamento_local_texto("casos em Salvador se confirmam", "reserva_confirmatoria") is not None
    assert detectar_vazamento_local_texto("dengue em Recife SE 05", "reserva_confirmatoria") is not None
    assert detectar_vazamento_local_texto("óbitos em Curitiba. Se houver aumento", "reserva_confirmatoria") is not None
    assert detectar_vazamento_local_texto("casos em Salvador/SE", "reserva_confirmatoria") == "salvador"
    # Casos legítimos seguem permitidos
    assert detectar_vazamento_local_texto("casos em Aracaju/SE", "reserva_confirmatoria") is None
    assert detectar_vazamento_local_texto("casos em Aracaju/SE 2024", "reserva_confirmatoria") is None
    assert detectar_vazamento_local_texto("casos em Traipu, AL, na SE 33", "dev_interno") is None

    # 1.2: Sigla isolada de UF de outros papéis detectada + guarda institucional MS
    assert detectar_vazamento_local_texto("taxa de dengue em SP na SE 10 de 2025", "reserva_confirmatoria") == "SP"
    assert detectar_vazamento_local_texto("óbitos no RJ", "reserva_confirmatoria") == "RJ"
    assert detectar_vazamento_local_texto("casos em Campinas (SP)", "reserva_confirmatoria") == "SP"
    assert detectar_vazamento_local_texto("incidência no MS", "reserva_confirmatoria") == "MS"
    assert detectar_vazamento_local_texto("segundo o manual do MS em 2024", "reserva_confirmatoria") is None
    assert detectar_vazamento_local_texto("diretriz do guia de vigilância do MS", "reserva_confirmatoria") is None
    assert detectar_vazamento_local_texto("Ministério da Saúde (MS) orienta", "reserva_confirmatoria") is None
    assert detectar_qualquer_local_texto("manual do MS") is None
    assert detectar_qualquer_local_texto("taxa em SP") == "SP"

    # 1.3: Pontuação interna impede falso positivo em n-grama e contexto locativo
    assert detectar_vazamento_local_texto("casos em Campo? Grande aumento", "treino") is None
    assert detectar_vazamento_local_texto("casos em Belo? Horizonte amplo", "dev_interno") is None
    assert detectar_vazamento_local_texto("no bairro Porto? Seguro afirmar", "dev_interno") != "bairro porto seguro"
    assert detectar_vazamento_local_texto("O que mudou na cidade? Saúde pública", "treino") is None

    # 1.4: Hífen/apóstrofo em Mun/UF e bloqueio de corte espúrio por 'de' em bairro composto
    assert _RE_MUN_UF.findall("casos em Machadinho D'Oeste/RO") == [("casos em Machadinho D'Oeste", "RO")]
    assert _RE_MUN_UF.findall("casos em Xique-Xique/BA") == [("casos em Xique-Xique", "BA")]
    assert _detectar_mun_uf_proibido(
        "casos em Machadinho D'Oeste/RO",
        frozenset({"ro"}),
        {"ro": frozenset({"machadinho d oeste"})},
    ) == "machadinho d oeste/RO"
    assert _RE_BAIRRO_MUN_PAR.findall("no bairro Alto de Pinheiros") == []

    # 1.5: Topônimos unigramas em minúscula após 'em' (março, saúde, contagem, campanha, etc.) e termo clínico Rio de Janeiro/Caracas
    assert detectar_vazamento_local_texto("casos de dengue em março de 2025", "reserva_confirmatoria") is None
    assert detectar_vazamento_local_texto("arboviroses de importância em saúde pública", "reserva_confirmatoria") is None
    assert detectar_vazamento_local_texto("em contagem de notificações na campanha vacinal", "reserva_confirmatoria") is None
    assert detectar_vazamento_local_texto("internação em quadro agudo e barreiras de acesso", "reserva_confirmatoria") is None
    assert detectar_vazamento_local_texto("critério Rio de Janeiro/Caracas para HIV", "reserva_confirmatoria") is None
    assert detectar_vazamento_local_texto("casos em Recife em março de 2025", "reserva_confirmatoria") == "recife"
    assert detectar_vazamento_local_texto("casos em Contagem e em Barreiras", "reserva_confirmatoria") == "contagem"
    assert detectar_vazamento_local_texto("óbitos em Porto", "reserva_confirmatoria") == "porto"
    assert detectar_vazamento_local_texto("casos no município de marco", "reserva_confirmatoria") == "marco"
    assert detectar_vazamento_local_texto("óbitos em belo horizonte", "reserva_confirmatoria") == "belo horizonte"
    assert detectar_vazamento_local_texto("casos no Rio de Janeiro em 2025", "reserva_confirmatoria") == "rio de janeiro"


