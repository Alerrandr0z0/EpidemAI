from difflib import SequenceMatcher
import json
from pathlib import Path

from experiments.nlu_caminho_b.empacotar_etapa5 import empacotar_braco
from experiments.nlu_caminho_b.gerar_dados_etapa5 import _norm
from experiments.nlu_caminho_b.gerar_dados_etapa5_v3 import (
    _gerar_dev_transferencia_b_v2,
    _gerar_dose_v3,
    _sanear_adicionais_treino_v3,
)
from experiments.nlu_caminho_b.gerar_dados_etapa5_v3_1 import _gerar_dose_v3_1
from experiments.nlu_caminho_b.preflight_dados import verificar_qualidade_estrutural


def test_dose_v3_1_estrutura_contagem_e_disjuncao():
    dose_v3_1 = _gerar_dose_v3_1()
    assert len(dose_v3_1) == 110
    clar = [x for x in dose_v3_1 if x.componentes[0].decisao == "clarificar"]
    fe = [x for x in dose_v3_1 if x.componentes[0].decisao == "fora_escopo"]
    assert len(clar) == 65
    assert len(fe) == 45

    adicionais = _sanear_adicionais_treino_v3()
    dose_v3 = _gerar_dose_v3()
    novos_dicts = [x.model_dump() for x in dose_v3_1]
    assert verificar_qualidade_estrutural(novos_dicts, [], min_arestas_dev=0) == []

    textos_all = [_norm(x.entrada.pergunta) for x in adicionais + dose_v3 + dose_v3_1]
    assert len(textos_all) == len(set(textos_all))

    dev_b2 = _gerar_dev_transferencia_b_v2()
    fams_trn = {x.familia_id for x in dose_v3_1}
    fams_dev = {x.familia_id for x in dev_b2}
    assert not (fams_trn & fams_dev)

    dev_norm = {_norm(x.entrada.pergunta) for x in dev_b2}
    bench_path = Path(__file__).resolve().parents[1] / "experiments/nlu_caminho_b/benchmark_180.jsonl"
    bench_norm = (
        {_norm(json.loads(ln)["pergunta"]) for ln in bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        if bench_path.is_file()
        else set()
    )
    for item in dose_v3_1:
        q = _norm(item.entrada.pergunta)
        assert q not in dev_norm
        assert all(SequenceMatcher(None, q, d).ratio() < 0.85 for d in dev_norm)
        assert all(SequenceMatcher(None, q, b).ratio() < 0.85 for b in bench_norm)


def test_empacotar_candidata_v3_1_offline(tmp_path):
    dados_v3_1 = Path(__file__).resolve().parents[1] / "experiments/nlu_caminho_b/dados_etapa5_v3_1"
    if not (dados_v3_1 / "treino_caminho_b.jsonl").is_file():
        return
    res = empacotar_braco("candidata", tmp_path / "cand_v3_1.zip", dados_dir=dados_v3_1)
    assert Path(res["zip"]).is_file()
    assert res["bytes"] > 0
