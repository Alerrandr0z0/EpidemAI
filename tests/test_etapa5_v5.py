"""Testes unitários e de invariantes da Etapa 5 v5 (saneamento 100%, [DATA_REF], ontologia, GECA e MCD)."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import zipfile

from epidemai.nlu.canon_trecho_nlu import trecho_canonico
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU
from experiments.dataset_analitico.treinar_nlu_cli import (
    CAMPOS_CONFIG_OBRIGATORIOS,
    CAMPOS_CONFIG_OPCIONAIS,
    validar_config,
)
from experiments.nlu_caminho_b.empacotar_etapa5 import empacotar_braco
from experiments.nlu_caminho_b.gerar_dados_etapa5 import _norm
from experiments.nlu_caminho_b.gerar_dados_etapa5_v5 import (
    _auditar_mcd_componentes,
    _contar_cobertura_estrutural,
    _contar_pares_texto_identico_multi_decisao,
    _item_1comp_canonico,
    _item_multi_canonico,
    _sanear_100_canonico,
)
from experiments.nlu_caminho_b.preflight_dados import verificar_qualidade_estrutural
from experiments.nlu_caminho_b.run_etapa5_colab import (
    _resolver_manifestos_etapa5,
    _validar_transferencia,
)

RAIZ = Path(__file__).resolve().parents[1]
DADOS_V5 = RAIZ / "experiments" / "nlu_caminho_b" / "dados_etapa5_v5"
DADOS_V4 = RAIZ / "experiments" / "nlu_caminho_b" / "dados_etapa5_v4"
CONFIG_V5 = RAIZ / "experiments" / "nlu_caminho_b" / "config_cb_v5.json"


def _carregar_jsonl(caminho: Path) -> list[AnotacaoNLU]:
    return [
        AnotacaoNLU.model_validate(json.loads(ln))
        for ln in caminho.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def test_config_v5_valida_e_desliga_gate_energia():
    cfg = json.loads(CONFIG_V5.read_text(encoding="utf-8"))
    validar_config(cfg)
    desconhecidas = set(cfg) - (CAMPOS_CONFIG_OBRIGATORIOS | CAMPOS_CONFIG_OPCIONAIS)
    assert not desconhecidas
    assert cfg["limiar_energia"] is None
    assert cfg["decodificacao_global_dag"] is True
    assert cfg["absorver_spans_ponte"] is False
    assert cfg["usar_data_referencia"] is True
    assert cfg["calibrar_temperatura"] is True
    assert any(c["margem_dependencia"] == 0.0 for c in cfg["candidatos_limiares"])


def test_sanear_100_canonico_remove_pontuacao_e_preserva_preambulo():
    item_1c = _item_1comp_canonico(
        "t_1c",
        "fam_pre",
        "quantos casos de dengue ocorreram em Natal/RN em 2025?",
        "executar",
        prefixo="Para subsidiar a reunião extraordinária da sala de situação desta semana, ",
    )
    assert trecho_canonico(item_1c.entrada, item_1c.componentes[0].trecho)
    assert not item_1c.componentes[0].trecho.texto.endswith("?")
    assert item_1c.componentes[0].trecho.inicio > 0
    assert len(item_1c.entrada.pergunta[: item_1c.componentes[0].trecho.inicio].split()) > 6

    item_multi = _item_multi_canonico(
        "t_mc",
        "fam_ponte",
        [
            ("Apure as internações de SRAG em Recife/PE em 2025.", "executar", []),
            ("qual a conduta do guia para esses casos?", "documental", ["c0"]),
        ],
        ligador=", e, considerando exclusivamente o mesmo conjunto assistencial delimitado anteriormente, ",
    )
    assert all(trecho_canonico(item_multi.entrada, c.trecho) for c in item_multi.componentes)
    assert _sanear_100_canonico(item_multi) == item_multi


def test_dados_v5_saneamento_zero_nao_canonicos_em_todos_os_splits():
    splits = (
        "treino_caminho_b.jsonl",
        "treino_controle.jsonl",
        "dev_epoca.jsonl",
        "dev_calibracao.jsonl",
        "dev_transferencia_b.jsonl",
    )
    for nome in splits:
        arq = DADOS_V5 / nome
        assert arq.is_file(), f"Arquivo ausente: {arq}"
        itens = _carregar_jsonl(arq)
        for it in itens:
            for comp in it.componentes:
                assert trecho_canonico(it.entrada, comp.trecho), f"{nome}:{it.id} não canônico: {comp.trecho.texto!r}"
                assert comp.trecho.texto[0] not in ".,;:?!" and comp.trecho.texto[-1] not in ".,;:?!"

    rel = json.loads((DADOS_V5 / "relatorio_generalizacao_v5.json").read_text(encoding="utf-8"))
    for nome_split, metricas in rel["saneamento_canonico"].items():
        assert metricas["n_nao_canonicos"] == 0, f"{nome_split} com spans não canônicos"
        assert metricas["n_borda_pontuacao"] == 0
        assert metricas["pct_nao_canonicos"] == 0.0


def test_dados_v5_matriz_contrafactual_dataref_e_ontologia():
    treino = _carregar_jsonl(DADOS_V5 / "treino_caminho_b.jsonl")
    datas_ref = json.loads((DADOS_V5 / "datas_referencia_por_id.json").read_text(encoding="utf-8"))

    cf = _contar_pares_texto_identico_multi_decisao(treino, datas_ref)
    assert cf["n_pares_texto_identico_multi_decisao"] >= 300
    assert set(cf["estilos"]) >= {"nominal", "telegrafico", "verbal_passado"}
    assert set(cf["eixos"]) >= {"ano", "mes_se", "ddmm"}
    for ano in range(2019, 2031):
        assert str(ano) in cf["anos_executar"]
        assert str(ano) in cf["anos_nao_respondivel"]

    # Bloco separado de conflito verbal x [DATA_REF] alinhado à base v7
    conflitos = [it for it in treino if it.familia_id == "v5_conflito_verbal_dataref"]
    assert len(conflitos) >= 30
    assert all(c.decisao == "nao_respondível" for it in conflitos for c in it.componentes)

    # Alinhamento ontológico Opção A: zero v4_clar_ddmm_incompleto; presença de executar sem loc e sem ano
    assert not any(it.familia_id == "v4_clar_ddmm_incompleto" for it in treino)
    assert any(it.familia_id == "v5_exec_sem_municipio" and it.componentes[0].decisao == "executar" for it in treino)
    assert any(it.familia_id == "v5_exec_sem_ano" and it.componentes[0].decisao == "executar" for it in treino)
    assert any(it.familia_id == "v5_clar_vagueza" and it.componentes[0].decisao == "clarificar" for it in treino)


def test_dados_v5_geca_calibracao_e_controle_pareado():
    treino = _carregar_jsonl(DADOS_V5 / "treino_caminho_b.jsonl")
    novos = [it for it in treino if it.id.startswith("cb_v5_")]
    cob = _contar_cobertura_estrutural(novos)
    assert cob["n_divergente_total"] >= 150
    assert cob["n_divergente_elipse"] >= 50
    assert cob["n_divergente_explicito"] >= 50
    assert cob["n_cataforico_total"] >= 150
    assert cob["n_moldes_cataforicos"] > 4
    assert 3 <= cob["cataforico_dir_palavras_min"] <= cob["cataforico_dir_palavras_max"] <= 12
    assert cob["n_linear_3_4_total"] >= 120
    assert cob["n_preambulos_ou_pontes_longas"] >= 100
    assert cob["n_nr_em_multi_dependente"] >= 20

    dev_cal = _carregar_jsonl(DADOS_V5 / "dev_calibracao.jsonl")
    assert len(dev_cal) >= 400
    aridades = Counter(len(it.componentes) for it in dev_cal)
    assert aridades[1] >= 140
    assert aridades[2] >= 95
    assert aridades[3] >= 95
    assert aridades[4] >= 50

    ctrl = _carregar_jsonl(DADOS_V5 / "treino_controle.jsonl")
    assert len(ctrl) == 4000
    # Controle pareado possui anos realinhados (2024..2027) em executar, igual a dev_epoca
    anos_ctrl_exec = {
        ano
        for it in ctrl
        for c in it.componentes
        if c.decisao == "executar"
        for ano in ("2024", "2025", "2026", "2027")
        if ano in c.trecho.texto
    }
    assert anos_ctrl_exec == {"2024", "2025", "2026", "2027"}


def test_dados_v5_mcd_disjuncao_e_empacotamento(tmp_path):
    treino = _carregar_jsonl(DADOS_V5 / "treino_caminho_b.jsonl")
    dev_cal = _carregar_jsonl(DADOS_V5 / "dev_calibracao.jsonl")
    dev_b = _carregar_jsonl(DADOS_V5 / "dev_transferencia_b.jsonl")
    ctrl = _carregar_jsonl(DADOS_V5 / "treino_controle.jsonl")
    datas_ref = json.loads((DADOS_V5 / "datas_referencia_por_id.json").read_text(encoding="utf-8"))

    assert len(dev_b) >= 300
    assert sum(1 for it in dev_b if it.familia_id == "dev_b_exec_inedito") >= 40
    assert verificar_qualidade_estrutural(
        [x.model_dump() for x in treino if x.id.startswith("cb_v5_")],
        [x.model_dump() for x in dev_b],
        min_arestas_dev=25,
    ) == []

    mcd_trn = _auditar_mcd_componentes(dev_b, treino, limiar_seq=0.80)
    mcd_cal = _auditar_mcd_componentes(dev_b, dev_cal, limiar_seq=0.80)
    for mcd in (mcd_trn, mcd_cal):
        assert mcd["exQ"] == 0
        assert mcd["exC"] == 0
        assert mcd["exEsqC"] == 0
        assert mcd["seqC_ge_limiar"] == 0

    rel = json.loads((DADOS_V5 / "relatorio_generalizacao_v5.json").read_text(encoding="utf-8"))
    assert rel["bpe_temporal"]["executar_ddmm_insuficiente"] == []
    assert rel["bpe_temporal"]["nr_concentracao_ano_max"] <= 0.30
    assert rel["atalhos_data_referencia"]["n_sem_data_ref"] == 0
    assert rel["atalhos_data_referencia"]["n_atalhos_criticos"] == 0
    assert rel["atalhos_data_referencia_dev"]["n_sem_data_ref"] == 0
    assert rel["atalhos_data_referencia_cal"]["n_sem_data_ref"] == 0
    assert rel["atalhos_data_referencia_ctrl"]["n_sem_data_ref"] == 0
    assert all(v == 0 for v in rel["mcd_disjuncao"]["colisoes_externas"].values())

    for grupo in (treino, ctrl, dev_cal, dev_b):
        assert {_norm(it.id) for it in grupo} <= {_norm(k) for k in datas_ref}

    _validar_transferencia(_resolver_manifestos_etapa5(DADOS_V5))
    for braco in ("controle", "candidata"):
        info = empacotar_braco(
            braco,
            tmp_path / f"{braco}_v5.zip",
            dados_dir=DADOS_V5,
            config_path=CONFIG_V5,
        )
        assert Path(info["zip"]).is_file()
        with zipfile.ZipFile(info["zip"]) as zf:
            assert "experiments/nlu_caminho_b/dados_etapa5/datas_referencia_por_id.json" in set(zf.namelist())

    # dados_etapa5_v4 congelado e preservado como regressão histórica
    assert (DADOS_V4 / "dev_transferencia_b.jsonl").is_file()
    assert len(_carregar_jsonl(DADOS_V4 / "dev_transferencia_b.jsonl")) == 240
