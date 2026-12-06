import json
from pathlib import Path

from experiments.nlu_caminho_b.empacotar_etapa5 import empacotar_braco
from experiments.nlu_caminho_b.gerar_dados_etapa5 import _norm
from experiments.nlu_caminho_b.gerar_dados_etapa5_v3 import (
    _gerar_dev_calibracao_misto,
    _gerar_dev_transferencia_b_v2,
    _gerar_dose_v3,
    _sanear_adicionais_treino_v3,
)
from experiments.nlu_caminho_b.preflight_dados import (
    verificar_dados,
    verificar_qualidade_estrutural,
)


def test_dev_transferencia_b_v2_estrutura_e_arestas():
    dev_b2 = _gerar_dev_transferencia_b_v2()
    assert len(dev_b2) == 200
    ineditos = [x for x in dev_b2 if x.familia_id == "dev_b_exec_inedito"]
    assert len(ineditos) == 40
    total_arestas = sum(len(c.depende_de) for x in dev_b2 for c in x.componentes)
    assert total_arestas == 30
    dev_dicts = [x.model_dump() for x in dev_b2]
    assert verificar_qualidade_estrutural([], dev_dicts, min_arestas_dev=25) == []
    assert verificar_dados([], dev_dicts, estrito=True, min_arestas_dev=25, tamanho_dev_esperado=200) == []


def test_dev_calibracao_misto_estrutura_e_separacao():
    v7_cal_path = Path(__file__).resolve().parents[1] / "data/dataset_analitico/nlu_unificado/v7/dev_calibracao.jsonl"
    if not v7_cal_path.is_file():
        return
    from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU

    v7_cal = [
        AnotacaoNLU.model_validate(json.loads(ln))
        for ln in v7_cal_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    misto = _gerar_dev_calibracao_misto(v7_cal)
    assert len(misto) == 300
    novos_dicts = [x.model_dump() for x in misto[150:]]
    assert verificar_qualidade_estrutural([], novos_dicts, min_arestas_dev=25) == []


def test_dose_v3_e_adicionais_saneados_sem_erros_estruturais():
    adicionais = _sanear_adicionais_treino_v3()
    dose_v3 = _gerar_dose_v3()
    assert len(adicionais) == 1000
    assert len(dose_v3) == 490
    multis_v3 = [x for x in dose_v3 if len(x.componentes) > 1]
    assert len(multis_v3) == 320
    assert sum(len(c.depende_de) for x in multis_v3 for c in x.componentes) >= 150
    novos_dicts = [x.model_dump() for x in adicionais + dose_v3]
    assert verificar_qualidade_estrutural(novos_dicts, [], min_arestas_dev=0) == []

    textos = [_norm(x.entrada.pergunta) for x in adicionais + dose_v3]
    assert len(textos) == len(set(textos))


def test_disjuncao_v3_contra_dev_b_v2_e_benchmark():
    dev_b2 = _gerar_dev_transferencia_b_v2()
    dose_v3 = _gerar_dose_v3()
    adicionais = _sanear_adicionais_treino_v3()

    fams_trn = {x.familia_id for x in adicionais + dose_v3}
    fams_dev = {x.familia_id for x in dev_b2}
    assert not (fams_trn & fams_dev)

    txt_trn = {_norm(x.entrada.pergunta) for x in adicionais + dose_v3}
    txt_dev = {_norm(x.entrada.pergunta) for x in dev_b2}
    assert not (txt_trn & txt_dev)


def test_empacotar_candidata_v3_offline(tmp_path):
    dados_v3 = Path(__file__).resolve().parents[1] / "experiments/nlu_caminho_b/dados_etapa5_v3"
    if not (dados_v3 / "treino_caminho_b.jsonl").is_file():
        return
    res = empacotar_braco("candidata", tmp_path / "cand_v3.zip", dados_dir=dados_v3)
    assert Path(res["zip"]).is_file()
    assert res["bytes"] > 0
